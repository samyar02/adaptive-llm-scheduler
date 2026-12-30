import importlib.util
import unittest

from adaptive_llm_scheduler.early_exit import _passes, generate_with_early_exit


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ["torch", "transformers"]),
                     "Optional model dependencies not installed")
class EarlyExitTests(unittest.TestCase):
    def test_confidence_and_agreement_boundaries(self):
        import torch
        same = torch.tensor([[10.0, 0.0]])
        other = torch.tensor([[0.0, 10.0]])
        self.assertTrue(_passes(same, same, 0.99)[0])
        self.assertFalse(_passes(same, other, 0.80)[0])
        self.assertFalse(_passes(same, same, 1.0)[0])

    def test_early_path_and_full_depth_fallback(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(3)
        config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=3, num_attention_heads=2,
                             num_key_value_heads=1, max_position_embeddings=128)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
        ids = torch.tensor([[1, 2, 3]])
        mask = torch.ones_like(ids)
        early_ids, early = generate_with_early_exit(model, ids, mask, 2, 2, 0.01)
        self.assertEqual(early_ids, (0,))
        self.assertEqual(early["early_steps"], 1)
        self.assertEqual(early["fallbacks"], 0)
        self.assertEqual(early["executed_decoder_token_blocks"], 6)
        fallback_ids, fallback = generate_with_early_exit(model, ids, mask, 2, 2, 0.99)
        self.assertEqual(fallback_ids, (0,))
        self.assertEqual(fallback["early_steps"], 0)
        self.assertEqual(fallback["fallbacks"], 1)
        self.assertEqual(fallback["final_depth"], 3)
        self.assertEqual(fallback["executed_decoder_token_blocks"], 15)


if __name__ == "__main__":
    unittest.main()
