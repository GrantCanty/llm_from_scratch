"""Tests for PackedMetadata and single-call batched varlen FA4 dispatch."""
import unittest

import torch

from decoder.model import GPTModel
from decoder.packed_metadata import build_packed_metadata
from decoder.self_attention import MultiHeadedAttention


class TestPackedMetadata(unittest.TestCase):
    def test_full_packed_rows_produce_exact_cu_seqlens_and_no_valid_indices(self):
        in_idx = torch.zeros((2, 6), dtype=torch.long)
        doc_ids = torch.tensor([
            [0, 0, 1, 1, 1, 2],
            [0, 0, 0, 1, 1, 1],
        ])
        meta = build_packed_metadata(in_idx, document_ids=doc_ids)
        self.assertIsNone(meta.valid_indices)
        self.assertEqual(meta.num_valid_tokens, 12)
        self.assertEqual(meta.cu_seqlens.dtype, torch.int32)
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 2, 5, 6, 9, 12])
        self.assertEqual(meta.max_seqlen, 3)
        self.assertEqual(meta.position_ids.tolist(), [
            [0, 1, 0, 1, 2, 0],
            [0, 1, 2, 0, 1, 2],
        ])

    def test_right_padded_rows_exclude_padding_from_cu_seqlens(self):
        in_idx = torch.zeros((2, 5), dtype=torch.long)
        mask = torch.tensor([
            [True, True, True, True, False],
            [True, True, True, False, False],
        ])
        doc_ids = torch.tensor([
            [0, 0, 1, 1, -1],
            [0, 0, 0, -1, -1],
        ])
        meta = build_packed_metadata(in_idx, attention_mask=mask, document_ids=doc_ids)
        self.assertEqual(meta.num_valid_tokens, 7)
        self.assertEqual(meta.valid_indices.tolist(), [0, 1, 2, 3, 5, 6, 7])
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 2, 4, 7])
        self.assertEqual(meta.max_seqlen, 3)
        self.assertEqual(meta.position_ids.tolist(), [
            [0, 1, 0, 1, 0],
            [0, 1, 2, 0, 0],
        ])

    def test_varlen_fa4_dispatch_calls_kernel_once_with_keyword_args(self):
        calls = []

        def fake_varlen(q, k, v, **kwargs):
            calls.append((q.shape, k.shape, v.shape, kwargs))
            return q * 2.0, None

        def fail_dense(*args, **kwargs):
            raise AssertionError("Dense per-row flash_attn_func should not be called when varlen is available")

        att = MultiHeadedAttention(
            d_in=8, d_out=8, context_len=6, dropout=0.0, num_heads=2,
            attention_backend="fa4",
            flash_attn_func=fail_dense,
            flash_attn_varlen_func=fake_varlen,
        )
        # Exercise _fa4_attention directly on CPU with bf16 tensors to verify dispatch logic.
        bsz, seq_len = 2, 5
        q = torch.randn(bsz, seq_len, 2, 4, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        mask = torch.tensor([
            [True, True, True, True, False],
            [True, True, True, False, False],
        ])
        doc_ids = torch.tensor([
            [0, 0, 1, 1, -1],
            [0, 0, 0, -1, -1],
        ])
        meta = build_packed_metadata(q[:, :, 0, 0], attention_mask=mask, document_ids=doc_ids)
        out = att._fa4_attention(q, k, v, mask, 0.0, doc_ids, seq_meta=meta)

        self.assertEqual(len(calls), 1)
        q_shape, _, _, kwargs = calls[0]
        self.assertEqual(q_shape, (7, 2, 4))
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 2, 4, 7])
        self.assertEqual(kwargs["cu_seqlens_k"].tolist(), [0, 2, 4, 7])
        self.assertEqual(kwargs["max_seqlen_q"], 3)
        self.assertEqual(kwargs["max_seqlen_k"], 3)
        self.assertTrue(kwargs["causal"])
        # Padding positions must be zeroed.
        self.assertTrue(torch.equal(out[0, 4], torch.zeros(2, 4, dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(out[1, 3:], torch.zeros(2, 2, 4, dtype=torch.bfloat16)))
        self.assertTrue(torch.allclose(out[0, :4], q[0, :4] * 2.0))

    def test_gpt_model_reuses_one_packed_metadata_across_all_blocks(self):
        cfg = dict(
            vocab_size=32, context_length=8, emb_dim=8, n_heads=2, n_layers=3,
            drop_rate=0.0, qkv_bias=False, attention_backend='sdpa',
        )
        m = GPTModel(cfg)
        seen = []
        for block in m.trf_blocks:
            orig = block.att.forward

            def wrapped(x, attention_mask=None, document_ids=None, seq_meta=None, _orig=orig):
                seen.append(seq_meta)
                return _orig(x, attention_mask=attention_mask, document_ids=document_ids, seq_meta=seq_meta)

            block.att.forward = wrapped

        in_idx = torch.randint(0, 32, (2, 6))
        doc_ids = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 2]])
        logits = m(in_idx, document_ids=doc_ids)
        self.assertEqual(logits.shape, (2, 6, 32))
        self.assertEqual(len(seen), 3)
        self.assertIsNotNone(seen[0])
        self.assertIs(seen[0], seen[1])
        self.assertIs(seen[1], seen[2])

    def test_all_true_attention_mask_skips_valid_indices(self):
        in_idx = torch.zeros((2, 6), dtype=torch.long)
        mask = torch.ones((2, 6), dtype=torch.bool)
        doc_ids = torch.tensor([
            [0, 0, 1, 1, 1, 2],
            [0, 0, 0, 1, 1, 1],
        ])
        meta = build_packed_metadata(in_idx, attention_mask=mask, document_ids=doc_ids)
        self.assertIsNone(meta.valid_indices)
        self.assertEqual(meta.num_valid_tokens, 12)
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 2, 5, 6, 9, 12])

    def test_flex_backend_matches_sdpa_and_reuses_block_mask(self):
        try:
            from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
        except ImportError:
            self.skipTest("torch.nn.attention.flex_attention not available in this PyTorch build")

        base_cfg = dict(
            vocab_size=32, context_length=8, emb_dim=16, n_heads=2, n_layers=3,
            drop_rate=0.0, qkv_bias=False,
        )
        torch.manual_seed(0)
        sdpa_model = GPTModel({**base_cfg, "attention_backend": "sdpa"})
        flex_model = GPTModel({**base_cfg, "attention_backend": "flex"})
        flex_model.load_state_dict(sdpa_model.state_dict())

        seen_masks = []
        for block in flex_model.trf_blocks:
            orig_fwd = block.att.forward

            def wrapped(x, attention_mask=None, document_ids=None, seq_meta=None, _orig=orig_fwd):
                out = _orig(x, attention_mask=attention_mask, document_ids=document_ids, seq_meta=seq_meta)
                seen_masks.append(seq_meta.block_mask)
                return out

            block.att.forward = wrapped

        in_idx = torch.randint(0, 32, (2, 6))
        mask = torch.tensor([
            [True, True, True, True, True, False],
            [True, True, True, True, False, False],
        ])
        doc_ids = torch.tensor([
            [0, 0, 1, 1, 1, -1],
            [0, 0, 0, 1, -1, -1],
        ])

        with torch.no_grad():
            logits_sdpa = sdpa_model(in_idx, attention_mask=mask, document_ids=doc_ids)
            logits_flex = flex_model(in_idx, attention_mask=mask, document_ids=doc_ids)

        # Valid token logits must match SDPA closely.
        self.assertTrue(torch.allclose(logits_flex[mask], logits_sdpa[mask], atol=1e-4, rtol=1e-4))
        # One BlockMask must be built once and reused across all 3 layers.
        self.assertEqual(len(seen_masks), 3)
        self.assertIsNotNone(seen_masks[0])
        self.assertIs(seen_masks[0], seen_masks[1])
        self.assertIs(seen_masks[1], seen_masks[2])

        if torch.cuda.is_available():
            flex_cuda = flex_model.cuda()
            out_cuda = flex_cuda(in_idx.cuda(), attention_mask=mask.cuda(), document_ids=doc_ids.cuda())
            out_cuda[mask.cuda()].float().mean().backward()
            for p in flex_cuda.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()
