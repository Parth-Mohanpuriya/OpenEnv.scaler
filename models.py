"""
Typed Pydantic models for the Integrated Clinical Decision Support System.

Defines Action, Observation, and State structures for the OpenEnv RL environment
that simulates hospital patient management under constrained resources.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class Stability(str, enum.Enum):
    IMPROVING = "improving"
    STABLE = "stable"
    CRITICAL = "critical"


class ActionType(str, enum.Enum):
    """All discrete actions the agent can take."""
    PRIORITIZE = "prioritize"          # Triage / escalate a patient
    ASSIGN_ICU = "assign_icu"          # Assign an ICU bed
    ASSIGN_VENTILATOR = "assign_ventilator"  # Assign a ventilator
    TREAT = "treat"                    # Administer standard treatment
    ADJUST_ADHERENCE = "adjust_adherence"    # Improve medication adherence
    MONITOR = "monitor"                # Observe without acting


class ResourceType(str, enum.Enum):
    ICU_BED = "icu_bed"
    VENTILATOR = "ventilator"
    NONE = "none"


# ── Patient Model ─────────────────────────────────────────────────────────────

class Patient(BaseModel):
    """Represents a single patient in the hospital."""
    id: int = Field(..., description="Unique patient identifier")
    severity: float = Field(..., ge=0.0, le=100.0, description="Severity score 0-100")
    stability: Stability = Field(default=Stability.STABLE, description="Current stability status")
    wait_time: int = Field(default=0, ge=0, description="Time steps since arrival")
    assigned_resource: ResourceType = Field(default=ResourceType.NONE, description="Assigned resource type")
    adherence: float = Field(default=0.5, ge=0.0, le=1.0, description="Medication adherence level 0-1")
    recovery_progress: float = Field(default=0.0, ge=0.0, le=1.0, description="Recovery progress 0-1")
    is_being_treated: bool = Field(default=False, description="Whether actively receiving treatment")
    admitted_step: int = Field(default=0, description="Time step when the patient arrived")
    discharged: bool = Field(default=False, description="Whether patient has been discharged (recovered)")
    deceased: bool = Field(default=False, description="Whether patient has died")

    class Config:
        use_enum_values = False


# ── Resource Model ────────────────────────────────────────────────────────────

class Resources(BaseModel):
    """Available hospital resources."""
    total_icu_beds: int = Field(default=5, ge=0)
    available_icu_beds: int = Field(default=5, ge=0)
    total_ventilators: int = Field(default=3, ge=0)
    available_ventilators: int = Field(default=3, ge=0)
    total_doctors: int = Field(default=4, ge=0)
    available_doctors: int = Field(default=4, ge=0)


# ── Action ────────────────────────────────────────────────────────────────────

class ClinicalAction(BaseModel):
    """Action the agent takes at each step.

    The agent selects an action_type and optionally targets a patient_id.
    """
    action_type: ActionType = Field(..., description="Type of clinical action")
    patient_id: Optional[int] = Field(
        default=None,
        description="Target patient ID (not required for monitor action)"
    )


# ── Observation ───────────────────────────────────────────────────────────────

class ClinicalObservation(BaseModel):
    """What the agent observes after each step."""
    patients: List[Patient] = Field(default_factory=list, description="List of active patients")
    resources: Resources = Field(default_factory=Resources, description="Current resource availability")
    time_step: int = Field(default=0, ge=0, description="Current global time step")
    reward: float = Field(default=0.0, description="Reward received at this step")
    reward_breakdown: Dict[str, float] = Field(default_factory=dict, description="Detailed components of the reward")
    done: bool = Field(default=False, description="Whether the episode is terminated")
    truncated: bool = Field(default=False, description="Whether the episode is truncated")
    message: str = Field(default="", description="Human-readable feedback message")

    # Summary statistics for agent decision-making
    total_patients_treated: int = Field(default=0, ge=0)
    total_patients_recovered: int = Field(default=0, ge=0)
    total_patients_deceased: int = Field(default=0, ge=0)
    total_patients_arrived: int = Field(default=0, ge=0)


# ── State (episode metadata) ─────────────────────────────────────────────────

class ClinicalState(BaseModel):
    """Episode-level metadata and accumulated statistics."""
    episode_id: str = Field(default="", description="Unique episode identifier")
    step_count: int = Field(default=0, ge=0, description="Number of steps taken")
    total_reward: float = Field(default=0.0, description="Cumulative reward")
    survival_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    avg_recovery_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_wait_time: float = Field(default=0.0, ge=0.0)
    resource_efficiency: float = Field(default=0.0, ge=0.0, le=1.0)
    is_done: bool = Field(default=False)


# ── Task Configuration ────────────────────────────────────────────────────────

class TaskConfig(BaseModel):
    """Configuration for a task difficulty level."""
    name: str
    description: str
    task_goal: str = "Manage patients effectively."
    max_steps: int = 50
    max_critical_failures: int = 3
    initial_patients: int = 3
    max_patients: int = 10
    arrival_rate: float = 0.3           # probability of new patient per step
    icu_beds: int = 5
    ventilators: int = 3
    doctors: int = 4
    severity_range: tuple = (20.0, 80.0)  # (min, max) severity for new patients
    adherence_decay_rate: float = 0.02    # how fast adherence degrades without intervention
    deterioration_rate: float = 0.05      # base rate of patient deterioration
    recovery_rate: float = 0.03           # base rate of recovery with treatment
    seed: Optional[int] = None            # random seed for reproducibility

    class Config:
        arbitrary_types_allowed = True
