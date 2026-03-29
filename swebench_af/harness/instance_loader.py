"""
Load SWE-bench instances from HuggingFace dataset.
"""

import random
from typing import Optional

from swebench_af.types import SWEbenchInstance
from swebench_af.constants import DIFFICULTY_EASY_MAX_TESTS, DIFFICULTY_MEDIUM_MAX_TESTS


class InstanceLoader:
    """Load and manage SWE-bench instances."""

    @staticmethod
    def load_instances(
        num: int,
        stratify: str = "balanced",
        seed: int = 42
    ) -> list[SWEbenchInstance]:
        """
        Load SWE-bench instances from HuggingFace dataset.

        Args:
            num: Number of instances to load
            stratify: Stratification strategy: "easy", "medium", "hard", or "balanced"
            seed: Random seed for reproducibility

        Returns:
            List of SWEbenchInstance objects

        Raises:
            ImportError: If datasets package is not installed
            ValueError: If stratify value is invalid
        """
        if stratify not in ("easy", "medium", "hard", "balanced"):
            raise ValueError(
                f"stratify must be 'easy', 'medium', 'hard', or 'balanced', got '{stratify}'"
            )

        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError(
                "The 'datasets' package is required to load SWE-bench instances. "
                "Install it with: pip install datasets"
            ) from e

        # Load the SWE-bench Verified dataset
        dataset = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

        # Convert to instances
        instances = [
            SWEbenchInstance(
                instance_id=item["instance_id"],
                repo=item["repo"],
                base_commit=item["base_commit"],
                problem_statement=item["problem_statement"],
                hints_text=item.get("hints_text", ""),
                fail_to_pass=item.get("fail_to_pass", []),
                pass_to_pass=item.get("pass_to_pass", []),
                environment_setup_commit=item.get("environment_setup_commit", ""),
                version=item.get("version", ""),
                difficulty=None,  # Will be assigned below
            )
            for item in dataset
        ]

        # Assign difficulty by heuristic if needed
        instances = _assign_difficulty(instances)

        # Apply stratification
        if stratify == "balanced":
            instances = _stratify_balanced(instances, num, seed)
        else:
            instances = _stratify_single(instances, stratify, num, seed)

        return instances


def _assign_difficulty(instances: list[SWEbenchInstance]) -> list[SWEbenchInstance]:
    """
    Assign difficulty label to instances based on fail_to_pass count.

    Heuristic:
    - easy: <= DIFFICULTY_EASY_MAX_TESTS
    - medium: <= DIFFICULTY_MEDIUM_MAX_TESTS
    - hard: > DIFFICULTY_MEDIUM_MAX_TESTS
    """
    for instance in instances:
        fail_count = len(instance.fail_to_pass)
        if fail_count <= DIFFICULTY_EASY_MAX_TESTS:
            instance.difficulty = "easy"
        elif fail_count <= DIFFICULTY_MEDIUM_MAX_TESTS:
            instance.difficulty = "medium"
        else:
            instance.difficulty = "hard"

    return instances


def _stratify_balanced(
    instances: list[SWEbenchInstance],
    num: int,
    seed: int
) -> list[SWEbenchInstance]:
    """
    Split evenly across difficulties and return num instances.
    """
    random.seed(seed)

    # Group by difficulty
    easy = [i for i in instances if i.difficulty == "easy"]
    medium = [i for i in instances if i.difficulty == "medium"]
    hard = [i for i in instances if i.difficulty == "hard"]

    # Shuffle each group
    random.shuffle(easy)
    random.shuffle(medium)
    random.shuffle(hard)

    # Distribute num across difficulties
    per_difficulty = num // 3
    remainder = num % 3

    easy_count = per_difficulty + (1 if remainder > 0 else 0)
    medium_count = per_difficulty + (1 if remainder > 1 else 0)
    hard_count = per_difficulty

    result = (
        easy[:easy_count]
        + medium[:medium_count]
        + hard[:hard_count]
    )

    # Shuffle result to interleave difficulties
    random.shuffle(result)

    return result[:num]


def _stratify_single(
    instances: list[SWEbenchInstance],
    difficulty: str,
    num: int,
    seed: int
) -> list[SWEbenchInstance]:
    """
    Filter to single difficulty and return num instances.
    """
    random.seed(seed)

    filtered = [i for i in instances if i.difficulty == difficulty]
    random.shuffle(filtered)

    return filtered[:num]
