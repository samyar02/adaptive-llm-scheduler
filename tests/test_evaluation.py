import unittest

from adaptive_llm_scheduler.evaluation import (
    accuracy, exact_match, prepare_example, select_subsets,
)


class ScoringTests(unittest.TestCase):
    def test_hand_checked_scores_and_failures(self):
        # Entirely synthetic examples; no benchmark text is embedded here.
        predictions = [" blue", "Blue", " blue.", "\nblue extra", None, " "]
        self.assertEqual(accuracy(predictions, ["blue"] * 6), 2 / 6)
        self.assertEqual(exact_match("blue.", "blue."), 1)

    def test_reference_is_withheld_and_prompt_is_preserved(self):
        example = prepare_example("  A small robot chose\nblue.  ")
        self.assertEqual(example.prompt, "  A small robot chose")
        self.assertEqual(example.reference, "blue.")
        self.assertNotIn(example.reference, example.prompt)

    def test_invalid_inputs_fail_explicitly(self):
        for text in ["", "  ", "single"]:
            with self.assertRaises(ValueError):
                prepare_example(text)
        for reference in ["", "two words", " word "]:
            with self.assertRaises(ValueError):
                exact_match("word", reference)
        for predictions, references in [([], []), (["a"], ["a", "b"])]:
            with self.assertRaises(ValueError):
                accuracy(predictions, references)


class SubsetTests(unittest.TestCase):
    def setUp(self):
        self.examples = [prepare_example(f"Synthetic context {i} answer") for i in range(12)]

    def test_reordering_duplicates_and_split_isolation(self):
        duplicate = prepare_example("Synthetic  context 0 answer")
        first = select_subsets(self.examples + [duplicate], calibration_size=4, evaluation_size=4)
        second = select_subsets(list(reversed(self.examples + [duplicate])), calibration_size=4, evaluation_size=4)
        self.assertEqual(first, second)
        groups = [{e.sample_id for e in first[name]} for name in first]
        self.assertEqual([len(g) for g in groups], [4, 4, 4])
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_seed_and_shortfall(self):
        first = select_subsets(self.examples, calibration_size=4, evaluation_size=4)
        other = select_subsets(self.examples, calibration_size=4, evaluation_size=4, seed=43)
        self.assertNotEqual(first, other)
        with self.assertRaises(ValueError):
            select_subsets(self.examples)
        with self.assertRaises(ValueError):
            select_subsets(self.examples, calibration_size=0)


if __name__ == "__main__":
    unittest.main()
