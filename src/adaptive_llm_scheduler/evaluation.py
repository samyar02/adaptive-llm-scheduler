"""Backend-independent last-word scoring and reproducible subset selection."""

from dataclasses import dataclass
import hashlib
import re
from collections.abc import Sequence


@dataclass(frozen=True)
class Example:
    sample_id: str
    prompt: str
    reference: str


def prepare_example(text: str) -> Example:
    """Withhold the final whitespace-delimited word; preserve prompt text."""
    match = re.fullmatch(r"(.*\S)\s+(\S+)\s*", text, flags=re.DOTALL)
    if match is None:
        raise ValueError("An example needs context and a final word")
    canonical = " ".join(text.split())
    sample_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return Example(sample_id, match[1], match[2])


def predicted_word(completion: str) -> str:
    """Score only generated continuation, never the echoed prompt."""
    words = completion.split()
    return words[0] if words else ""


def exact_match(completion: str | None, reference: str) -> int:
    """Case/punctuation-sensitive first-word match; failures count as wrong."""
    if not reference or len(reference.split()) != 1 or reference != reference.strip():
        raise ValueError("Reference must be exactly one nonempty word")
    return int(completion is not None and predicted_word(completion) == reference)


def accuracy(completions: Sequence[str | None], references: Sequence[str]) -> float:
    if not references or len(completions) != len(references):
        raise ValueError("Nonempty, equally sized predictions and references required")
    return sum(exact_match(p, r) for p, r in zip(completions, references)) / len(references)


def select_subsets(
    examples: Sequence[Example], *, calibration_size: int = 256,
    evaluation_size: int = 256, seed: int = 42,
) -> dict[str, list[Example]]:
    """Partition eligible examples by seeded content hash, independent of row order.

    Tokenizer eligibility filtering is the caller's responsibility. Duplicate
    contexts/targets, including whitespace variants, must never cross splits.
    """
    if calibration_size <= 0 or evaluation_size <= 0:
        raise ValueError("Subset sizes must be positive")
    unique: dict[str, Example] = {}
    for example in examples:
        # Deterministic representative even if whitespace variants are reordered.
        previous = unique.get(example.sample_id)
        if previous is None or (example.prompt, example.reference) < (previous.prompt, previous.reference):
            unique[example.sample_id] = example
    ordered = sorted(unique.values(), key=lambda e: (
        hashlib.sha256(f"{seed}:{e.sample_id}".encode("utf-8")).hexdigest(), e.sample_id
    ))
    boundary = calibration_size + evaluation_size
    if len(ordered) < boundary:
        raise ValueError("Insufficient unique eligible examples; do not shrink silently")
    return {
        "calibration": ordered[:calibration_size],
        "evaluation": ordered[calibration_size:boundary],
        "reserve": ordered[boundary:],
    }
