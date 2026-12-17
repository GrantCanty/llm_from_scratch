import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from decoder.decoder import Decoder
from decoder.evaluation import evaluate_bpb
from decoder.model import GPTModel, RMSNorm
from decoder.optimizers import build_optimizer
from decoder.self_attention import MultiHeadedAttention, RotaryEmbedding
from decoder.utils import calc_metrics_loader


class _DummyTokenizer:
    eot_token = 0

    def encode(self, text, allowed_special=None):
        return [1 + (b % 15) for b in text.encode("utf-8")]

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)


class RMSNormAndRoPETests(unittest.TestCase):
    def test_rmsnorm_forward_and_backward_match_manual(self):
        torch.manual_seed(7)
        layer = RMSNorm(8, eps=1e-6).double()
        with torch.no_grad():
            layer.weight.uniform_(0.5, 1.5)
        x = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()

        rms = torch.sqrt(ref_x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected = (ref_x / rms) * layer.weight
        actual = layer(x)
        torch.testing.assert_close(actual, expected)

        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (x, layer.weight), upstream)
        expected_grads = torch.autograd.grad(expected, (ref_x, layer.weight), upstream)
        for a, b in zip(actual_grads, expected_grads):
            torch.testing.assert_close(a, b)

    def test_rope_preserves_norms_and_relative_position_inner_product(self):
        torch.manual_seed(11)
        rope = RotaryEmbedding(head_dim=8, context_len=16, theta=10000.0)
        q = torch.randn(1, 1, 2, 8).expand(1, 6, 2, 8).clone()
        k = torch.randn(1, 1, 2, 8).expand(1, 6, 2, 8).clone()
        q_rot, k_rot = rope(q, k)

        torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1))
        torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1))

        # Relative offset m - n = 2 should produce identical dot products.
        dot_3_1 = (q_rot[0, 3] * k_rot[0, 1]).sum(dim=-1)
        dot_5_3 = (q_rot[0, 5] * k_rot[0, 3]).sum(dim=-1)
        torch.testing.assert_close(dot_3_1, dot_5_3)

        # Explicit 1D and 2D position_ids match implicit arange.
        pos_1d = torch.arange(6)
        q_1d, k_1d = rope(q, k, position_ids=pos_1d)
        torch.testing.assert_close(q_1d, q_rot)
        torch.testing.assert_close(k_1d, k_rot)

        pos_2d = pos_1d.unsqueeze(0)
        q_2d, k_2d = rope(q, k, position_ids=pos_2d)
        torch.testing.assert_close(q_2d, q_rot)
        torch.testing.assert_close(k_2d, k_rot)

    def test_rope_dtype_preservation_and_validation(self):
        rope = RotaryEmbedding(head_dim=8, context_len=16)
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            q = torch.randn(2, 4, 2, 8, dtype=dtype, requires_grad=True)
            k = torch.randn(2, 4, 2, 8, dtype=dtype, requires_grad=True)
            q_rot, k_rot = rope(q, k)
            self.assertEqual(q_rot.dtype, dtype)
            self.assertEqual(k_rot.dtype, dtype)
            (q_rot.float().sum() + k_rot.float().sum()).backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            self.assertTrue(torch.isfinite(k.grad).all())

        with self.assertRaisesRegex(ValueError, "even head_dim"):
            RotaryEmbedding(head_dim=7, context_len=8)
        with self.assertRaisesRegex(ValueError, "rope_theta"):
            RotaryEmbedding(head_dim=8, context_len=8, theta=0.0)

    def test_gpt_model_rmsnorm_rope_structure_and_packed_position_reset(self):
        cfg = dict(
            vocab_size=32, context_length=16, emb_dim=16,
            n_heads=2, n_layers=2, drop_rate=0.0, qkv_bias=False,
            norm_type="rmsnorm", pos_encoding="rope", rope_theta=10000.0,
        )
        model = GPTModel(cfg).eval()
        self.assertIsNone(model.pos_emb)
        self.assertIsInstance(model.final_norm, RMSNorm)
        for block in model.trf_blocks:
            self.assertIsInstance(block.norm1, RMSNorm)
            self.assertIsInstance(block.norm2, RMSNorm)
            self.assertIsNotNone(block.att.rotary_emb)

        # Packed document 1 should get RoPE positions starting at 0, matching standalone run.
        doc0 = torch.tensor([[3, 4, 5]])
        doc1 = torch.tensor([[7, 8, 9, 10]])
        packed_ids = torch.cat([doc0, doc1], dim=1)
        doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1]])
        packed_logits = model(packed_ids, document_ids=doc_ids)
        standalone_logits = model(doc1)
        torch.testing.assert_close(packed_logits[:, 3:], standalone_logits, atol=1e-5, rtol=1e-5)

        # Backward and optimizer partitioning (AdamW + Muon if available).
        model.train()
        logits = model(packed_ids, document_ids=doc_ids)
        F.cross_entropy(logits.flatten(0, 1), packed_ids.flatten()).backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        opt = build_optimizer(model, optimizer_type="muon" if hasattr(torch.optim, "Muon") else "adamw")
        opt.step()

    def test_invalid_norm_or_pos_encoding_rejected(self):
        base = dict(vocab_size=16, context_length=8, emb_dim=8, n_heads=2, n_layers=1, drop_rate=0.0, qkv_bias=True)
        with self.assertRaisesRegex(ValueError, "norm_type"):
            GPTModel({**base, "norm_type": "batchnorm"})
        with self.assertRaisesRegex(ValueError, "pos_encoding"):
            GPTModel({**base, "pos_encoding": "alibi"})

    def test_decoder_eval_metrics_generate_and_checkpoint_roundtrip(self):
        dec = Decoder(
            n_layers=1, emb_dim=16, n_heads=2, context_length=12, seed=42,
            vocab_size=32, norm_type="rmsnorm", pos_encoding="rope",
            rope_theta=50000.0, qkv_bias=False,
        )
        # Force CPU for deterministic unit test regardless of MPS availability.
        dec.device = torch.device("cpu")
        dec.reset_weights()

        tok = _DummyTokenizer()
        bpb = evaluate_bpb(dec.decoder_model, ["hello world"], tok)
        self.assertTrue(math.isfinite(bpb) and bpb > 0)

        batch = (torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]]))
        metrics = calc_metrics_loader([batch], dec.decoder_model, dec.device)
        self.assertTrue(math.isfinite(metrics["loss"]))

        sample = dec.generate("hi", tok, max_tokens=2, temperature=0.0, top_k=None)
        self.assertIsInstance(sample, str)

        dec.train([batch], [batch], num_epochs=1, eval_iter=1, drop_rate=0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "rmsnorm_rope.pth"
            dec.save_checkpoint(str(ckpt_path))

            resumed = Decoder(n_layers=1, emb_dim=16, n_heads=2, context_length=12, vocab_size=32)
            resumed.device = torch.device("cpu")
            resumed.reset_weights()
            resumed.resume(str(ckpt_path), [batch], [batch], num_epochs=2)
            self.assertEqual(resumed.GPT_CONFIG["norm_type"], "rmsnorm")
            self.assertEqual(resumed.GPT_CONFIG["pos_encoding"], "rope")
            self.assertEqual(resumed.GPT_CONFIG["rope_theta"], 50000.0)
            self.assertIsNone(resumed.decoder_model.pos_emb)
            self.assertIsInstance(resumed.decoder_model.final_norm, RMSNorm)
