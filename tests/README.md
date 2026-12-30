# Tests

Run standard-library tests from the repository root after the editable install with `python -m unittest discover -s tests -v`. `test_evaluation.py` checks hand-verified exact-match scores, reference withholding, input validation, reproducible selection, duplicate handling and split isolation. It uses synthetic text and needs neither a model nor downloaded data.
