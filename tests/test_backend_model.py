"""Opt-in integration check: downloads/loads the pinned real model on CPU."""

import os
import unittest

from adaptive_llm_scheduler.backend import InferenceRequest, TorchCPUBackend


@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1", "Set RUN_MODEL_TESTS=1 for real model checks")
class PinnedModelTests(unittest.TestCase):
    def test_pinned_baseline_repeats_and_exposes_real_stages(self):
        backend = TorchCPUBackend.load(local_files_only=True)
        request = InferenceRequest("The capital of France is", 8)
        first = backend.generate(request)
        second = backend.generate(request)
        self.assertEqual(first, second)
        self.assertTrue(first.completion.strip())
        info = backend.describe()
        self.assertTrue(info["pinned_checkpoint_loaded"])
        self.assertEqual(info["decoder_layers"], 30)
        self.assertEqual(info["parameter_count"], 134515008)
        self.assertEqual(info["dtype"], "float32")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["intra_op_threads"], 4)
        self.assertEqual(info["inter_op_threads"], 1)
        self.assertIn("decoder.30.mlp", backend.named_stages())


if __name__ == "__main__":
    unittest.main()
