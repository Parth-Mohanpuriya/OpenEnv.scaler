"""
Deterministic graders for the Integrated Clinical Decision Support System.

Each grader produces a normalised score in [0.0, 1.0], and a composite grader
combines them into a single final score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from models import ClinicalObservation, ClinicalState


@dataclass
class GradeResult:
    """Result from a single grader or the composite grader."""
    score: float          # normalised score in [0.0, 1.0]
    label: str            # human-readable name
    details: str = ""     # optional explanation


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


# ── Individual Graders ────────────────────────────────────────────────────────

def grade_survival_rate(state: ClinicalState) -> GradeResult:
    """Score based on the fraction of resolved patients who survived."""
    score = clamp(state.survival_rate)
    return GradeResult(
        score=score,
        label="Survival Rate",
        details=f"survival_rate={state.survival_rate:.3f}",
    )


def grade_recovery_progress(
    state: ClinicalState,
    remaining_patients: List[dict],
) -> GradeResult:
    """Score based on average recovery progress of all patients.

    Includes currently active patients (via observation) and the historical
    average tracked in state.
    """
    if remaining_patients:
        avg = sum(p.get("recovery_progress", 0) for p in remaining_patients) / len(
            remaining_patients
        )
        # Blend with state's average (gives credit for discharged patients)
        blended = 0.5 * state.avg_recovery_progress + 0.5 * avg
    else:
        blended = state.avg_recovery_progress

    score = clamp(blended)
    return GradeResult(
        score=score,
        label="Recovery Progress",
        details=f"avg_recovery={blended:.3f}",
    )


def grade_wait_time(state: ClinicalState, max_acceptable_wait: float = 15.0) -> GradeResult:
    """Score inversely proportional to average wait time.

    A wait time of 0 gives score 1.0; wait >= max_acceptable_wait gives ≈0.
    """
    if state.avg_wait_time <= 0:
        score = 1.0
    else:
        score = clamp(1.0 - state.avg_wait_time / max_acceptable_wait)
    return GradeResult(
        score=score,
        label="Wait Time",
        details=f"avg_wait={state.avg_wait_time:.2f}",
    )


def grade_resource_efficiency(state: ClinicalState) -> GradeResult:
    """Score based on how effectively resources were utilised.

    Ideal utilisation is around 60-85%.  Too low means waste, too high means
    over-stretched.
    """
    eff = state.resource_efficiency
    if eff < 0.3:
        score = eff / 0.3 * 0.5          # under-utilisation penalty
    elif eff <= 0.85:
        score = 0.5 + (eff - 0.3) / 0.55 * 0.5  # sweet spot
    else:
        score = max(0.3, 1.0 - (eff - 0.85) * 3)  # over-utilisation penalty

    score = clamp(score)
    return GradeResult(
        score=score,
        label="Resource Efficiency",
        details=f"utilisation={eff:.3f}",
    )


# ── Composite Grader ──────────────────────────────────────────────────────────

def grade_episode(
    state: ClinicalState,
    final_observation: ClinicalObservation,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, List[GradeResult]]:
    """Compute a composite score for a completed episode.

    Args:
        state: Final episode state.
        final_observation: Last observation returned by the env.
        weights: Optional dict mapping label → weight. Defaults to equal weights.

    Returns:
        (composite_score, list_of_individual_grades)
    """
    remaining = [p.model_dump() for p in final_observation.patients]

    grades = [
        grade_survival_rate(state),
        grade_recovery_progress(state, remaining),
        grade_wait_time(state),
        grade_resource_efficiency(state),
    ]

    if weights is None:
        weights = {
            "Survival Rate": 0.35,
            "Recovery Progress": 0.25,
            "Wait Time": 0.20,
            "Resource Efficiency": 0.20,
        }

    composite = 0.0
    total_weight = 0.0
    for g in grades:
        w = weights.get(g.label, 0.25)
        composite += g.score * w
        total_weight += w

    composite = clamp(composite / max(total_weight, 1e-9))
    return composite, grades
