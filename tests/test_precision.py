import importlib.util
import unittest

from adaptive_llm_scheduler.precision import _round_e3m2, _round_int4, prepare_precision


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional Torch dependency not installed")
class PrecisionTests(unittest.TestCase):
    def test_reference_rounding_preserves_shape_and_is_finite(self):
        import torch
        weights = torch.tensor([[0.0, -1.0, 0.125, 3.0, -8.0]])
        for transform in [_round_e3m2, _round_int4]:
            rounded = transform(weights)
            self.assertEqual(rounded.shape, weights.shape)
            self.assertTrue(torch.isfinite(rounded).all().item())
            self.assertEqual(rounded[0, 0].item(), 0.0)
            self.assertLessEqual((rounded - weights).abs().max().item(), 2.0)

    def test_decoder_only_transform_keeps_head_floating(self):
        import torch
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
                self.lm_head = torch.nn.Linear(4, 4)

        precisions = ["fp6", "int4"]
        if {"x86", "fbgemm"} & set(torch.backends.quantized.supported_engines):
            precisions.append("int8")
        for precision in precisions:
            model = FakeModel()
            original_head = model.lm_head.weight.detach().clone()
            details = prepare_precision(model, precision)
            self.assertTrue(torch.equal(model.lm_head.weight, original_head))
            self.assertEqual(details["affected_modules"], 1)
            self.assertIn(details["implementation"],
                          {"emulated_weight_rounding", "native_dynamic_linear"})

    def test_float16_cast_is_real(self):
        import torch
        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

        model = FakeModel()
        details = prepare_precision(model, "float16")
        self.assertEqual(details["effective_dtype"], "float16")
        self.assertTrue(all(p.dtype == torch.float16 for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
