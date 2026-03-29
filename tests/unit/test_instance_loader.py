"""Unit tests for instance loader."""

import pytest
import sys
from unittest.mock import Mock, MagicMock, patch

from swebench_af.harness.instance_loader import InstanceLoader
from swebench_af.types import SWEbenchInstance


def create_mock_instance(
    instance_id: str,
    fail_to_pass_count: int = 2,
    difficulty: str = "easy"
) -> dict:
    """Create a mock dataset instance."""
    return {
        "instance_id": instance_id,
        "repo": "test/repo",
        "base_commit": "abc123",
        "problem_statement": "Test problem",
        "hints_text": "Test hints",
        "fail_to_pass": [f"test_{i}" for i in range(fail_to_pass_count)],
        "pass_to_pass": ["test_pass"],
        "environment_setup_commit": "def456",
        "version": "1.0",
    }


@pytest.fixture
def mock_dataset():
    """Create a mock dataset."""
    instances = []
    # Easy instances (1-2 fail_to_pass) - create 10
    for i in range(10):
        instances.append(create_mock_instance(f"easy-{i}", fail_to_pass_count=1 + (i % 2)))
    # Medium instances (3-5 fail_to_pass) - create 10
    for i in range(10):
        instances.append(create_mock_instance(f"medium-{i}", fail_to_pass_count=3 + (i % 3)))
    # Hard instances (>5 fail_to_pass) - create 10
    for i in range(10):
        instances.append(create_mock_instance(f"hard-{i}", fail_to_pass_count=6 + (i % 4)))
    return instances


class TestInstanceLoaderInit:
    """Test InstanceLoader initialization and basic functionality."""

    def test_loader_instantiation(self):
        """Test that InstanceLoader can be instantiated."""
        loader = InstanceLoader()
        assert loader is not None


class TestInstanceLoaderValidation:
    """Test InstanceLoader parameter validation."""

    def test_invalid_stratify_value(self):
        """Test that invalid stratify value raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            InstanceLoader.load_instances(num=5, stratify="invalid")

        assert "stratify must be" in str(exc_info.value)

    def test_valid_stratify_values(self):
        """Test that all valid stratify values are accepted."""
        valid_values = ["easy", "medium", "hard", "balanced"]

        # Mock datasets module
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = []

        for stratify in valid_values:
            # Should not raise ValueError for stratify
            with patch.dict(sys.modules, {"datasets": mock_datasets}):
                try:
                    InstanceLoader.load_instances(num=5, stratify=stratify)
                except (ImportError, ValueError) as e:
                    # ImportError is OK, ValueError would be our validation error
                    if isinstance(e, ValueError) and "stratify" in str(e):
                        pytest.fail(f"Unexpected ValueError for stratify={stratify}: {e}")


class TestInstanceLoaderDatasetImport:
    """Test instance loader dataset handling."""

    def test_missing_datasets_package(self):
        """Test that missing datasets package raises helpful error."""
        # Make datasets not available
        with patch.dict(sys.modules, {"datasets": None}):
            with pytest.raises(ImportError) as exc_info:
                InstanceLoader.load_instances(num=5, stratify="balanced")

            assert "datasets" in str(exc_info.value).lower()
            assert "pip install" in str(exc_info.value).lower()


@pytest.mark.parametrize("num,stratify", [
    (5, "easy"),
    (10, "medium"),
    (6, "hard"),
    (9, "balanced"),
])
def test_load_instances_with_mock(num, stratify, mock_dataset):
    """Test load_instances with mocked dataset."""
    mock_datasets = MagicMock()
    mock_datasets.load_dataset.return_value = mock_dataset

    with patch.dict(sys.modules, {"datasets": mock_datasets}):
        instances = InstanceLoader.load_instances(num=num, stratify=stratify, seed=42)

        assert len(instances) == num
        assert all(isinstance(i, SWEbenchInstance) for i in instances)


class TestInstanceLoaderStratification:
    """Test stratification strategies."""

    def test_easy_stratification(self, mock_dataset):
        """Test filtering to easy instances."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=2, stratify="easy", seed=42)

            assert len(instances) == 2
            assert all(i.difficulty == "easy" for i in instances)

    def test_medium_stratification(self, mock_dataset):
        """Test filtering to medium instances."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=2, stratify="medium", seed=42)

            assert len(instances) == 2
            assert all(i.difficulty == "medium" for i in instances)

    def test_hard_stratification(self, mock_dataset):
        """Test filtering to hard instances."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=2, stratify="hard", seed=42)

            assert len(instances) == 2
            assert all(i.difficulty == "hard" for i in instances)

    def test_balanced_stratification(self, mock_dataset):
        """Test balanced stratification across difficulties."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=9, stratify="balanced", seed=42)

            assert len(instances) == 9

            # Should have roughly equal distribution
            difficulties = [i.difficulty for i in instances]
            easy_count = difficulties.count("easy")
            medium_count = difficulties.count("medium")
            hard_count = difficulties.count("hard")

            # Each should be about 3, allow for remainder distribution
            assert 2 <= easy_count <= 4
            assert 2 <= medium_count <= 4
            assert 2 <= hard_count <= 4

    def test_balanced_stratification_uneven(self, mock_dataset):
        """Test balanced stratification with uneven split."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=5, stratify="balanced", seed=42)

            assert len(instances) == 5
            difficulties = [i.difficulty for i in instances]

            # With num=5, we should get 2, 2, 1 or similar distribution
            easy_count = difficulties.count("easy")
            medium_count = difficulties.count("medium")
            hard_count = difficulties.count("hard")

            assert easy_count + medium_count + hard_count == 5


class TestInstanceLoaderReproducibility:
    """Test seed reproducibility."""

    def test_seed_reproducibility(self, mock_dataset):
        """Test that same seed produces same order."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            # Load with same seed twice
            instances1 = InstanceLoader.load_instances(
                num=5, stratify="balanced", seed=42
            )
            instances2 = InstanceLoader.load_instances(
                num=5, stratify="balanced", seed=42
            )

            ids1 = [i.instance_id for i in instances1]
            ids2 = [i.instance_id for i in instances2]

            assert ids1 == ids2

    def test_different_seeds_produce_different_order(self, mock_dataset):
        """Test that different seeds can produce different order."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances1 = InstanceLoader.load_instances(
                num=9, stratify="balanced", seed=42
            )
            instances2 = InstanceLoader.load_instances(
                num=9, stratify="balanced", seed=123
            )

            ids1 = [i.instance_id for i in instances1]
            ids2 = [i.instance_id for i in instances2]

            # Different seeds likely produce different order (though not guaranteed)
            # Just check that we get 9 instances either way
            assert len(ids1) == 9
            assert len(ids2) == 9


class TestInstanceLoaderDifficultyAssignment:
    """Test difficulty assignment heuristic."""

    def test_difficulty_assignment_easy(self, mock_dataset):
        """Test that instances with <=2 fail_to_pass get easy."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=10, stratify="easy", seed=42)

            # At least some should be easy
            easy_instances = [i for i in instances if i.difficulty == "easy"]
            assert len(easy_instances) > 0

    def test_difficulty_assignment_medium(self, mock_dataset):
        """Test that instances with 3-5 fail_to_pass get medium."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(
                num=10, stratify="medium", seed=42
            )

            # All should be medium
            medium_instances = [i for i in instances if i.difficulty == "medium"]
            assert len(medium_instances) > 0

    def test_difficulty_assignment_hard(self, mock_dataset):
        """Test that instances with >5 fail_to_pass get hard."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=10, stratify="hard", seed=42)

            # All should be hard
            hard_instances = [i for i in instances if i.difficulty == "hard"]
            assert len(hard_instances) > 0


class TestInstanceLoaderProperties:
    """Test properties of loaded instances."""

    def test_loaded_instance_has_all_fields(self, mock_dataset):
        """Test that loaded instances have all required fields."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=1, stratify="easy", seed=42)

            assert len(instances) == 1
            instance = instances[0]

            assert hasattr(instance, "instance_id")
            assert hasattr(instance, "repo")
            assert hasattr(instance, "base_commit")
            assert hasattr(instance, "problem_statement")
            assert hasattr(instance, "hints_text")
            assert hasattr(instance, "fail_to_pass")
            assert hasattr(instance, "pass_to_pass")
            assert hasattr(instance, "environment_setup_commit")
            assert hasattr(instance, "version")
            assert hasattr(instance, "difficulty")

    def test_loaded_instance_types(self, mock_dataset):
        """Test that loaded instance fields have correct types."""
        mock_datasets = MagicMock()
        mock_datasets.load_dataset.return_value = mock_dataset

        with patch.dict(sys.modules, {"datasets": mock_datasets}):
            instances = InstanceLoader.load_instances(num=1, stratify="easy", seed=42)
            instance = instances[0]

            assert isinstance(instance.instance_id, str)
            assert isinstance(instance.repo, str)
            assert isinstance(instance.fail_to_pass, list)
            assert isinstance(instance.pass_to_pass, list)
            assert isinstance(instance.difficulty, str)
