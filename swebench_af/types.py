"""
Shared dataclasses and enums for Attractor-Flow harness.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from pathlib import Path


class Regime(str, Enum):
    """Attractor flow regime classification."""
    STUCK = "STUCK"
    DIVERGING = "DIVERGING"
    CONVERGING = "CONVERGING"
    OSCILLATING = "OSCILLATING"
    EXPLORING = "EXPLORING"
    PLATEAU = "PLATEAU"
    CYCLING = "CYCLING"


class PolicyAction(str, Enum):
    """Policy intervention actions."""
    INJECT_PERTURBATION = "INJECT_PERTURBATION"
    RESTORE_CHECKPOINT = "RESTORE_CHECKPOINT"
    CHECKPOINT = "CHECKPOINT"
    SPAWN_PARALLEL = "SPAWN_PARALLEL"
    CONTINUE = "CONTINUE"
    REDUCE_TEMPERATURE = "REDUCE_TEMPERATURE"
    NUDGE = "NUDGE"


class ResolutionGrade(str, Enum):
    """Resolution status of a SWE-bench instance."""
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    NO = "NO"
    ERROR = "ERROR"


@dataclass
class SWEbenchInstance:
    """A single SWE-bench evaluation instance."""
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str
    fail_to_pass: list[str]  # test names that must go from FAIL to PASS
    pass_to_pass: list[str]  # test names that must remain passing
    environment_setup_commit: str
    version: str
    # difficulty label (easy/medium/hard) — derived from dataset or heuristic
    difficulty: Optional[str] = None


@dataclass
class EvaluationResults:
    """Results of running tests on a patch."""
    fail_to_pass_passed: list[str]    # which FAIL_TO_PASS tests now pass
    fail_to_pass_failed: list[str]    # which FAIL_TO_PASS tests still fail
    pass_to_pass_passed: list[str]    # which PASS_TO_PASS tests still pass
    pass_to_pass_regressed: list[str] # which PASS_TO_PASS tests broke
    grade: ResolutionGrade

    @property
    def fail_to_pass_count(self) -> int:
        return len(self.fail_to_pass_passed)

    @property
    def resolved(self) -> bool:
        """Returns True if all fail_to_pass tests pass and no regressions."""
        return self.grade == ResolutionGrade.FULL


@dataclass
class ScoreResult:
    """Lightweight scoring result from PatchScorer (for parallel branch selection)."""
    fail_to_pass_count: int           # number of FAIL_TO_PASS tests passing
    fail_to_pass_total: int
    pass_to_pass_regressed: int       # number of PASS_TO_PASS regressions
    patch_applied: bool
    error: Optional[str] = None

    @property
    def passed_all(self) -> bool:
        return (self.patch_applied
                and self.fail_to_pass_count == self.fail_to_pass_total
                and self.pass_to_pass_regressed == 0)


@dataclass
class PatchResult:
    """Result of a complete evaluation run."""
    instance_id: str
    patch: str                         # unified diff string
    mode: str                          # "baseline" or "attractor"
    resolution: ResolutionGrade = ResolutionGrade.NO
    steps_taken: int = 0
    parallel_branches: int = 0         # 0 = no PITCHFORK, 2 = bifurcation fired
    regimes_observed: list[str] = field(default_factory=list)
    interventions_applied: list[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class MetricsSnapshot:
    """Snapshot of metrics at a specific step."""
    step: int
    tool_call_count: int
    edited_files: list[str]            # unique file paths modified so far
    fail_to_pass_passing: list[str]    # which FAIL_TO_PASS tests pass right now
    fail_to_pass_total: int
    last_error: Optional[str] = None   # most recent exception/error text
    last_action_summary: Optional[str] = None  # brief summary of last tool call


@dataclass
class AgentState:
    """Agent state for a single evaluation episode."""
    instance_id: str
    episode_id: str                    # unique UUID per evaluation run
    step: int = 0
    max_steps: int = 30
    checkpoint_step: Optional[int] = None    # step index of last AF checkpoint
    checkpoint_context: Optional[list] = None  # agent messages at checkpoint
    consecutive_stuck_steps: int = 0
    temperature: float = 1.0
    metrics: Optional[MetricsSnapshot] = None

    @property
    def remaining_steps(self) -> int:
        return self.max_steps - self.step
