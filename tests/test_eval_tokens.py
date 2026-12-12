"""Tests for token-based evaluation scheduling (eval_tokens)."""
import tempfile
import unittest
from pathlib import Path

from torch.utils.data import DataLoader

from decoder import Decoder
from decoder.packing import CausalLMCollator
from decoder.sampling import ResumableBatchSampler


def _make_loaders(batch_size, *, num_examples=24, seq_len=9, eot_id=15):
    items = [{'input_ids': [(i + j) % eot_id for j in range(seq_len)], 'document_ids': [0] * seq_len}
             for i in range(num_examples)]
    collator = CausalLMCollator(seq_len - 1, eot_id)
    train = DataLoader(items, batch_sampler=ResumableBatchSampler(items, batch_size, shuffle=False),
                       collate_fn=collator)
    val = DataLoader(items[:4], batch_size=2, shuffle=False, collate_fn=collator)
    return train, val


class TestEvalTokens(unittest.TestCase):
    def test_different_batch_sizes_align_by_tokens(self):
        # Each example has 8 scored tokens.
        # batch_size=1 -> 8 tokens/step; batch_size=2 -> 16 tokens/step.
        # With eval_tokens=32, both should eval at step 0 and then at 32, 64, 96, ...
        results = {}
        for bs in (1, 2):
            train, val = _make_loaders(bs, num_examples=20)
            d = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=8, vocab_size=16, seed=42)
            out = d.train(train, val, num_epochs=1, eval_freq=999, eval_iter=1,
                          eval_tokens=32, learning_rate=1e-3, warmup_steps=0, adaptive_clip=False)
            results[bs] = out[6]  # track_tokens_seen

        # Both start at step 0 (8 vs 16 tokens), then hit the exact same 32-token multiples.
        self.assertEqual(results[1][1:], [32, 64, 96, 128, 160])
        self.assertEqual(results[2][1:], [32, 64, 96, 128, 160])

    def test_next_eval_tokens_persists_across_resume(self):
        train_full, val_full = _make_loaders(1, num_examples=16)
        d_full = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=8, vocab_size=16, seed=42)
        expected_tokens = d_full.train(
            train_full, val_full, num_epochs=1, eval_freq=999, eval_iter=1,
            eval_tokens=32, learning_rate=1e-3, warmup_steps=0, adaptive_clip=False,
        )[6]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / 'ckpt.pth'
            train1, val1 = _make_loaders(1, num_examples=16)
            d1 = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=8, vocab_size=16, seed=42)
            d1.train(train1, val1, num_epochs=1, max_updates=6, eval_freq=999, eval_iter=1,
                     eval_tokens=32, learning_rate=1e-3, warmup_steps=0, adaptive_clip=False)
            d1.save_checkpoint(str(ckpt))
            self.assertEqual(d1.training_state['eval_tokens'], 32)
            self.assertEqual(d1.training_state['next_eval_tokens'], 64)

            train2, val2 = _make_loaders(1, num_examples=16)
            d2 = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=8, vocab_size=16, seed=42)
            resumed_tokens = d2.resume(str(ckpt), train2, val2)[6]

        self.assertEqual(resumed_tokens, expected_tokens)

    def test_invalid_eval_tokens_raises(self):
        train, val = _make_loaders(1, num_examples=4)
        for bad in (0, -10, True):
            d = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=8, vocab_size=16, seed=42)
            with self.assertRaisesRegex(ValueError, 'eval_tokens'):
                d.train(train, val, num_epochs=1, eval_freq=1, eval_iter=1,
                        eval_tokens=bad, learning_rate=1e-3, warmup_steps=0)


if __name__ == '__main__':
    unittest.main()
