"""
Task definitions for the Integrated Clinical Decision Support System.

Three difficulty levels: Easy, Medium, Hard.
Each task returns a deterministic TaskConfig that controls the environment
parameters (patient count, resources, dynamics rates, etc.).
"""

from models import TaskConfig


def get_task(level: str) -> TaskConfig:
    """Return a TaskConfig for the given difficulty level.

    Args:
        level: One of 'easy', 'medium', 'hard'.
    """
    level = level.strip().lower()
    if level == "easy":
        return easy_task()
    elif level == "medium":
        return medium_task()
    elif level == "hard":
        return hard_task()
    else:
        raise ValueError(f"Unknown task level: {level!r}. Choose easy/medium/hard.")


def easy_task() -> TaskConfig:
    """Easy: Small patient load, generous resources, slow deterioration.

    The agent should stabilise critical patients and demonstrate basic triage.
    """
    return TaskConfig(
        name="easy",
        description="Manage a small number of patients with ample resources.",
        task_goal="stabilize all",
        max_steps=30,
        max_critical_failures=1,
        initial_patients=3,
        max_patients=3,
        arrival_rate=0.0,
        icu_beds=4,
        ventilators=3,
        doctors=4,
        severity_range=(20.0, 65.0),
        adherence_decay_rate=0.01,
        deterioration_rate=0.03,
        recovery_rate=0.05,
        seed=42,
    )


def medium_task() -> TaskConfig:
    """Medium: Moderate patient volume, balanced resources, moderate dynamics.

    The agent must balance triage across multiple patients and allocate
    ICU/ventilator resources wisely.
    """
    return TaskConfig(
        name="medium",
        description="Handle occasional surges with moderate resources.",
        task_goal="balance triage + allocation",
        max_steps=50,
        max_critical_failures=2,
        initial_patients=5,
        max_patients=10,
        arrival_rate=0.30,
        icu_beds=4,
        ventilators=3,
        doctors=4,
        severity_range=(25.0, 80.0),
        adherence_decay_rate=0.02,
        deterioration_rate=0.05,
        recovery_rate=0.04,
        seed=42,
    )


def hard_task() -> TaskConfig:
    """Hard: High patient volume, scarce resources, aggressive dynamics.

    The agent must handle dynamic arrivals, optimise long-term adherence,
    and make difficult triage decisions under severe resource constraints.
    """
    return TaskConfig(
        name="hard",
        description="Handle dynamic patient arrivals under severe resource constraints.",
        task_goal="maximize survival + recovery",
        max_steps=80,
        max_critical_failures=3,
        initial_patients=7,
        max_patients=15,
        arrival_rate=0.45,
        icu_beds=3,
        ventilators=2,
        doctors=3,
        severity_range=(30.0, 95.0),
        adherence_decay_rate=0.03,
        deterioration_rate=0.07,
        recovery_rate=0.03,
        seed=42,
    )
