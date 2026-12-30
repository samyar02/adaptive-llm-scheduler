import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from adaptive_llm_scheduler.backend import (
    BackendConfig, ExecutionOptions, InferenceRequest, TorchCPUBackend,
    UnsupportedConfiguration,
)


class ConfigurationTests(unittest.TestCase):
    def test_only_implemented_controls_are_accepted(self):
        ExecutionOptions().validate()
        for options in [ExecutionOptions(precision="float16"),
                        ExecutionOptions(precision="fp6"),
                        ExecutionOptions(precision="int8"),
                        ExecutionOptions(precision="int4"),
                        ExecutionOptions(attention_window=128),
                        ExecutionOptions(token_keep_ratio=0.5),
                        ExecutionOptions(exit_depth=15)]:
            with self.assertRaises(UnsupportedConfiguration):
                options.validate()

    def test_config_and_request_envelopes(self):
        for kwargs in [dict(revision="main"), dict(model_id="another/model"),
                       dict(max_input_tokens=513), dict(max_new_tokens=0),
                       dict(intra_op_threads=True)]:
            with self.assertRaises(ValueError):
                BackendConfig(**kwargs)
        for kwargs in [dict(prompt=" "), dict(prompt="a", max_new_tokens=0),
                       dict(prompt="a", seed=-1)]:
            with self.assertRaises(ValueError):
                InferenceRequest(**kwargs)

    def test_selection_rejects_silent_fallback(self):
        selection = json.loads(Path("configs/backend-selection.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(selection))
            self.assertEqual(BackendConfig.from_selection(path), BackendConfig())
            selection["backend"]["device"] = "cuda"
            path.write_text(json.dumps(selection))
            with self.assertRaises(UnsupportedConfiguration):
                BackendConfig.from_selection(path)


HAS_BACKEND = all(importlib.util.find_spec(name) for name in ["torch", "transformers"])


@unittest.skipUnless(HAS_BACKEND, "Optional CPU backend dependencies not installed")
class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(42)
        config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2,
                             num_key_value_heads=1, max_position_embeddings=1024)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config)

        class Tokenizer:
            def __call__(self, text, **kwargs):
                assert kwargs["add_special_tokens"] is False
                ids = torch.tensor([[1] * len(text.split())])
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

            def decode(self, ids, **kwargs):
                assert kwargs == dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
                return " ".join(str(i) for i in ids if i != 0)

        self.backend = TorchCPUBackend(model, Tokenizer(), BackendConfig(max_input_tokens=8))

    def test_generation_is_deterministic_and_contains_only_new_tokens(self):
        import torch
        stages = self.backend.named_stages()
        seen = []
        handle = stages["decoder.1"].register_forward_pre_hook(
            lambda module, args: seen.append((module.training, torch.is_grad_enabled()))
        )
        try:
            first = self.backend.generate(InferenceRequest("one two three", 4))
            second = self.backend.generate(InferenceRequest("one two three", 4))
        finally:
            handle.remove()
        self.assertEqual(first, second)
        self.assertEqual(first.input_token_count, 3)
        self.assertTrue(1 <= len(first.generated_token_ids) <= 4)
        self.assertEqual(first.completion, " ".join(str(i) for i in first.generated_token_ids if i))
        self.assertTrue(seen)
        self.assertTrue(all(pair == (False, False) for pair in seen))
        self.assertIn("decoder.2.attention", stages)
        self.assertIn("decoder.2.mlp", stages)
        self.assertTrue(self.backend.capabilities[0].supported)
        self.assertTrue(all(not c.supported for c in self.backend.capabilities[1:]))

    def test_no_truncation_or_unsupported_option_substitution(self):
        for request in [InferenceRequest(" ".join(["one"] * 9)),
                        InferenceRequest("one", 65)]:
            with self.assertRaises(ValueError):
                self.backend.generate(request)
        with self.assertRaises(UnsupportedConfiguration):
            self.backend.generate(InferenceRequest("one"), ExecutionOptions(exit_depth=1))

    def test_nonfinite_scores_fail_instead_of_being_repaired(self):
        import torch
        head = self.backend.named_stages()["output_head"]
        handle = head.register_forward_hook(
            lambda module, args, output: torch.full_like(output, float("nan"))
        )
        try:
            with self.assertRaises(FloatingPointError):
                self.backend.generate(InferenceRequest("one two", 2))
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
