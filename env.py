"""
Integrated Clinical Decision Support System – Core Environment.

Simulates a hospital where an AI agent manages patient triage, ICU resource
allocation, and treatment adherence under constrained resources.
"""

from __future__ import annotations

import math
import random
import uuid
from typing import Dict, List, Optional, Tuple

from models import (
    ActionType,
    ClinicalAction,
    ClinicalObservation,
    ClinicalState,
    Patient,
    ResourceType,
    Resources,
    Stability,
    TaskConfig,
)


class ClinicalDecisionEnv:
    """OpenEnv-compatible RL environment for clinical decision support.

    Lifecycle:  arrival → triage → resource allocation → treatment → outcome
    API:        reset() → step(action) → state()
    """

    def __init__(self, task_config: TaskConfig) -> None:
        self.config = task_config
        self._rng: random.Random = random.Random(task_config.seed)
        self._state = ClinicalState()
        self._patients: List[Patient] = []
        self._resources = Resources()
        self._next_patient_id: int = 0

        # Counters for scoring
        self._total_arrived: int = 0
        self._total_recovered: int = 0
        self._total_deceased: int = 0
        self._total_treated: int = 0
        self._total_wait_before_treatment: float = 0.0  # sum of wait times at first treatment
        self._patients_ever_treated: int = 0  # patients that received treatment at least once
        self._resource_utilisation_samples: List[float] = []

    # ── Public API ────────────────────────────────────────────────────────

    def reset(self) -> ClinicalObservation:
        """Initialise a new episode and return the first observation."""
        self._rng = random.Random(self.config.seed)
        self._state = ClinicalState(episode_id=str(uuid.uuid4()))
        self._patients = []
        self._next_patient_id = 0
        self._total_arrived = 0
        self._total_recovered = 0
        self._total_deceased = 0
        self._total_treated = 0
        self._total_wait_before_treatment = 0.0
        self._patients_ever_treated = 0
        self._resource_utilisation_samples = []

        # Reset resources
        self._resources = Resources(
            total_icu_beds=self.config.icu_beds,
            available_icu_beds=self.config.icu_beds,
            total_ventilators=self.config.ventilators,
            available_ventilators=self.config.ventilators,
            total_doctors=self.config.doctors,
            available_doctors=self.config.doctors,
        )

        # Admit initial patients
        for _ in range(self.config.initial_patients):
            self._admit_patient()

        return self._make_observation(reward=0.0, done=False, message="Episode started.")

    def step(self, action: ClinicalAction) -> ClinicalObservation:
        """Execute one agent action and advance the simulation by one tick."""
        if self._state.is_done:
            obs = self._make_observation(reward=0.0, done=True, message="Episode already finished.")
            obs.reward_breakdown = {}
            return obs

        message_parts: List[str] = []
        old_patients_state = {p.id: p.model_copy() for p in self._patients}
        self._deaths_this_step = 0
        self._recoveries_this_step = 0

        # 1. Apply action logic
        _, action_msg = self._execute_action(action)
        message_parts.append(f"[ACTION] {action.action_type.value}: {action_msg}")

        # 2. Advance patient states
        _, dynamics_msg = self._advance_dynamics()
        if dynamics_msg:
            message_parts.append(f"[DYNAMICS] {dynamics_msg}")

        arrival_msg = self._maybe_admit_new_patient()
        if arrival_msg:
            message_parts.append(f"[ADMISSION] {arrival_msg}")

        # 3. Calculate reward AFTER state update
        norm_reward, reward_breakdown = self._calculate_step_reward(old_patients_state, self._patients)

        # 4. Check done condition
        done = self._check_done()
        self._state.is_done = done

        # 5. Log details
        print(f"\\n--- STEP {self._state.step_count} ---")
        print(f"Action   : {action.action_type.value} target={action.patient_id}")
        for p in self._patients:
            old_p = old_patients_state.get(p.id)
            if old_p:
                print(f"Patient {p.id}: sev {old_p.severity:.1f}->{p.severity:.1f}, wait {old_p.wait_time}->{p.wait_time}, rec {old_p.recovery_progress:.2f}->{p.recovery_progress:.2f}")
        print(f"Reward   : {norm_reward:.3f} | Breakdown: {reward_breakdown}")

        # State updates
        self._record_resource_utilisation()
        self._state.step_count += 1
        self._state.total_reward += norm_reward
        self._update_state_statistics()

        obs = self._make_observation(
            reward=norm_reward,
            done=done,
            message=" | ".join(message_parts),
        )
        obs.reward_breakdown = reward_breakdown
        return obs

    def _calculate_step_reward(self, old_patients: dict, new_patients: list) -> Tuple[float, dict]:
        import math
        recovery_reward = 0.0
        wait_penalty = 0.0
        critical_penalty = 0.0
        resource_bonus = 0.0

        for p in new_patients:
            old_p = old_patients.get(p.id)
            if old_p:
                delta_rec = p.recovery_progress - old_p.recovery_progress
                if delta_rec > 0:
                    recovery_reward += delta_rec * 15.0  # Enhance scale for visibility

            # Wait penalty
            if not p.is_being_treated:
                wait_penalty += 0.05
            
            # Untreated critical penalty
            if p.stability == 'critical' and not p.is_being_treated:
                critical_penalty += 0.3
                
        # Resource efficiency bonus
        target_used = len([p for p in new_patients if p.stability == 'critical'])
        beds_used = self._resources.total_icu_beds - self._resources.available_icu_beds
        if beds_used > 0 and beds_used <= target_used + 1:
            resource_bonus += 0.15 * beds_used
        if beds_used > target_used + 2:
            critical_penalty += 0.2 * (beds_used - target_used)
            
        # Factoring in deaths and recoveries
        critical_penalty += self._deaths_this_step * 5.0
        recovery_reward += self._recoveries_this_step * 2.0

        raw_reward = recovery_reward + resource_bonus - wait_penalty - critical_penalty
        normalized = 1.0 / (1.0 + math.exp(-raw_reward))

        breakdown = {
            "recovery_reward": round(recovery_reward, 3),
            "wait_penalty": round(-wait_penalty, 3),
            "critical_penalty": round(-critical_penalty, 3),
            "resource_bonus": round(resource_bonus, 3)
        }
        return normalized, breakdown

    def state(self) -> ClinicalState:
        """Return current episode metadata."""
        return self._state.model_copy()

    # ── Action Execution ──────────────────────────────────────────────────

    def _execute_action(self, action: ClinicalAction) -> Tuple[float, str]:
        """Apply the chosen action and return (reward, message)."""
        if action.action_type == ActionType.MONITOR:
            return self._action_monitor()

        # All other actions require a valid patient
        patient = self._find_patient(action.patient_id)
        if patient is None:
            return -1.0, f"Invalid patient_id={action.patient_id}."

        dispatch = {
            ActionType.PRIORITIZE: self._action_prioritize,
            ActionType.ASSIGN_ICU: self._action_assign_icu,
            ActionType.ASSIGN_VENTILATOR: self._action_assign_ventilator,
            ActionType.TREAT: self._action_treat,
            ActionType.ADJUST_ADHERENCE: self._action_adjust_adherence,
        }
        handler = dispatch.get(action.action_type)
        if handler is None:
            return -0.5, f"Unknown action type: {action.action_type}"
        return handler(patient)

    def _action_monitor(self) -> Tuple[float, str]:
        """Do nothing – small penalty to discourage idling."""
        return -0.1, "Monitoring (no action taken)."

    def _action_prioritize(self, patient: Patient) -> Tuple[float, str]:
        """Triage / escalate a patient."""
        if patient.stability == Stability.CRITICAL and not patient.is_being_treated:
            patient.is_being_treated = True
            if self._resources.available_doctors > 0:
                self._resources.available_doctors -= 1
            self._total_treated += 1
            self._total_wait_before_treatment += patient.wait_time
            self._patients_ever_treated += 1
            return 2.0, f"Patient {patient.id} prioritised and treatment started."
        elif patient.stability != Stability.CRITICAL:
            # Mild reward for proactive prioritisation
            patient.is_being_treated = True
            if self._resources.available_doctors > 0:
                self._resources.available_doctors -= 1
            self._total_treated += 1
            self._total_wait_before_treatment += patient.wait_time
            self._patients_ever_treated += 1
            return 0.5, f"Patient {patient.id} prioritised (non-critical)."
        else:
            return -0.3, f"Patient {patient.id} is already being treated."

    def _action_assign_icu(self, patient: Patient) -> Tuple[float, str]:
        """Assign an ICU bed to a patient."""
        if self._resources.available_icu_beds <= 0:
            return -1.0, "No ICU beds available."
        if patient.assigned_resource == ResourceType.ICU_BED:
            return -0.5, f"Patient {patient.id} already has an ICU bed."

        # Release prior ventilator if upgrading
        if patient.assigned_resource == ResourceType.VENTILATOR:
            self._resources.available_ventilators += 1

        self._resources.available_icu_beds -= 1
        patient.assigned_resource = ResourceType.ICU_BED

        # ICU is most impactful for critical patients
        bonus = 2.5 if patient.stability == Stability.CRITICAL else 1.0
        return bonus, f"ICU bed assigned to patient {patient.id}."

    def _action_assign_ventilator(self, patient: Patient) -> Tuple[float, str]:
        """Assign a ventilator to a patient."""
        if self._resources.available_ventilators <= 0:
            return -1.0, "No ventilators available."
        if patient.assigned_resource == ResourceType.VENTILATOR:
            return -0.5, f"Patient {patient.id} already has a ventilator."
        if patient.assigned_resource == ResourceType.ICU_BED:
            return -0.3, f"Patient {patient.id} already has an ICU bed (higher priority)."

        self._resources.available_ventilators -= 1
        patient.assigned_resource = ResourceType.VENTILATOR

        bonus = 1.5 if patient.stability == Stability.CRITICAL else 0.5
        return bonus, f"Ventilator assigned to patient {patient.id}."

    def _action_treat(self, patient: Patient) -> Tuple[float, str]:
        """Administer standard treatment."""
        if patient.is_being_treated:
            return -0.2, f"Patient {patient.id} is already receiving treatment."

        if self._resources.available_doctors <= 0:
            return -0.8, "No doctors available to treat."

        self._resources.available_doctors -= 1
        patient.is_being_treated = True
        self._total_treated += 1
        self._total_wait_before_treatment += patient.wait_time
        self._patients_ever_treated += 1

        bonus = 1.5 if patient.stability == Stability.CRITICAL else 0.8
        return bonus, f"Treatment started for patient {patient.id}."

    def _action_adjust_adherence(self, patient: Patient) -> Tuple[float, str]:
        """Improve a patient's medication adherence."""
        old_adherence = patient.adherence
        improvement = 0.15 + self._rng.uniform(0.0, 0.1)
        patient.adherence = min(1.0, patient.adherence + improvement)
        delta = patient.adherence - old_adherence

        reward = delta * 3.0  # proportional to improvement
        return reward, (
            f"Patient {patient.id} adherence improved "
            f"{old_adherence:.2f} → {patient.adherence:.2f}."
        )

    # ── Environment Dynamics ──────────────────────────────────────────────

    def _advance_dynamics(self) -> Tuple[float, str]:
        """Advance all patient states by one tick.  Returns aggregate reward."""
        reward = 0.0
        messages: List[str] = []
        patients_to_remove: List[int] = []

        for patient in self._patients:
            if patient.discharged or patient.deceased:
                continue

            # Wait time only counts while NOT being treated
            if not patient.is_being_treated:
                patient.wait_time += 1

            # ── Adherence decay ──
            if not patient.is_being_treated:
                patient.adherence = max(
                    0.0, patient.adherence - self.config.adherence_decay_rate
                )

            # ── Recovery / deterioration ──
            recovery_delta = self._compute_recovery_delta(patient)
            patient.recovery_progress = max(0.0, min(1.0, patient.recovery_progress + recovery_delta))

            if recovery_delta > 0:
                reward += recovery_delta * 5.0  # reward for recovery progress
                if patient.stability == Stability.CRITICAL:
                    patient.stability = Stability.STABLE
                    reward += 1.0
                    messages.append(f"Patient {patient.id} stabilised.")
            else:
                reward += recovery_delta * 3.0  # penalty for deterioration (negative delta)

            # ── Severity update ──
            if recovery_delta < 0:
                patient.severity = min(100.0, patient.severity - recovery_delta * 50)
                if patient.severity >= 80 and patient.stability != Stability.CRITICAL:
                    patient.stability = Stability.CRITICAL
                    reward -= 2.0
                    messages.append(f"Patient {patient.id} became critical!")
            else:
                patient.severity = max(0.0, patient.severity - recovery_delta * 30)
                if patient.severity < 30 and patient.stability == Stability.CRITICAL:
                    patient.stability = Stability.IMPROVING
                elif patient.severity < 50 and patient.stability == Stability.STABLE:
                    patient.stability = Stability.IMPROVING

            # ── Wait time penalty ──
            if patient.wait_time > 5 and not patient.is_being_treated:
                reward -= 0.3 * (patient.wait_time / 10.0)

            # ── Discharge (fully recovered) ──
            if patient.recovery_progress >= 1.0:
                patient.discharged = True
                self._total_recovered += 1
                self._recoveries_this_step += 1
                self._release_resources(patient)
                messages.append(f"Patient {patient.id} recovered and discharged! 🎉")
                patients_to_remove.append(patient.id)
                continue

            # ── Death ──
            if patient.severity >= 100:
                patient.deceased = True
                self._total_deceased += 1
                self._deaths_this_step += 1
                self._release_resources(patient)
                messages.append(f"Patient {patient.id} deceased. 💀")
                patients_to_remove.append(patient.id)

        # Remove discharged / deceased from active list
        self._patients = [p for p in self._patients if p.id not in patients_to_remove]

        return reward, " | ".join(messages)

    def _compute_recovery_delta(self, patient: Patient) -> float:
        """Compute per-tick change in recovery_progress for a patient."""
        base = -self.config.deterioration_rate  # default: deterioration

        if patient.is_being_treated:
            base = self.config.recovery_rate

        # Resource bonuses
        if patient.assigned_resource == ResourceType.ICU_BED:
            base += 0.04
        elif patient.assigned_resource == ResourceType.VENTILATOR:
            base += 0.02

        # Adherence multiplier
        adherence_mult = 0.3 + 0.7 * patient.adherence  # range [0.3, 1.0]
        if base > 0:
            base *= adherence_mult
        else:
            # Poor adherence accelerates deterioration
            base *= (2.0 - adherence_mult)

        # Small stochastic noise
        noise = self._rng.gauss(0, 0.005)
        return base + noise

    # ── Patient Admission ─────────────────────────────────────────────────

    def _admit_patient(self) -> Patient:
        """Create and admit a new patient."""
        sev_min, sev_max = self.config.severity_range
        severity = self._rng.uniform(sev_min, sev_max)
        stability = (
            Stability.CRITICAL if severity >= 70
            else Stability.STABLE if severity >= 40
            else Stability.IMPROVING
        )
        adherence = self._rng.uniform(0.3, 0.8)
        patient = Patient(
            id=self._next_patient_id,
            severity=severity,
            stability=stability,
            adherence=adherence,
            admitted_step=self._state.step_count,
        )
        self._next_patient_id += 1
        self._patients.append(patient)
        self._total_arrived += 1
        return patient

    def _maybe_admit_new_patient(self) -> Optional[str]:
        """Stochastically admit a new patient based on arrival_rate."""
        active_count = len(self._patients)
        if active_count >= self.config.max_patients:
            return None
        if self._rng.random() < self.config.arrival_rate:
            p = self._admit_patient()
            status = "CRITICAL" if p.stability == Stability.CRITICAL else "stable"
            return f"New patient {p.id} arrived (severity={p.severity:.1f}, {status})."
        return None

    # ── Resource Management ───────────────────────────────────────────────

    def _release_resources(self, patient: Patient) -> None:
        """Free resources when a patient leaves the system."""
        if patient.assigned_resource == ResourceType.ICU_BED:
            self._resources.available_icu_beds = min(
                self._resources.total_icu_beds,
                self._resources.available_icu_beds + 1,
            )
        elif patient.assigned_resource == ResourceType.VENTILATOR:
            self._resources.available_ventilators = min(
                self._resources.total_ventilators,
                self._resources.available_ventilators + 1,
            )
        patient.assigned_resource = ResourceType.NONE

        if patient.is_being_treated:
            self._resources.available_doctors = min(
                self._resources.total_doctors,
                self._resources.available_doctors + 1,
            )
            patient.is_being_treated = False

    def _record_resource_utilisation(self) -> None:
        """Record resource utilisation snapshot for scoring."""
        total = (
            self._resources.total_icu_beds
            + self._resources.total_ventilators
            + self._resources.total_doctors
        )
        used = total - (
            self._resources.available_icu_beds
            + self._resources.available_ventilators
            + self._resources.available_doctors
        )
        utilisation = used / max(total, 1)
        self._resource_utilisation_samples.append(utilisation)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _find_patient(self, patient_id: Optional[int]) -> Optional[Patient]:
        if patient_id is None:
            return None
        for p in self._patients:
            if p.id == patient_id and not p.discharged and not p.deceased:
                return p
        return None

    def _check_done(self) -> bool:
        """Episode ends when max steps reached, all patients stabilized, or failure count breached."""
        if self._state.step_count >= self.config.max_steps:
            return True
        
        # Done if too many critical failures
        if self._total_deceased >= self.config.max_critical_failures:
            return True

        # Done if no active patients and we've seen enough arrivals
        if len(self._patients) == 0 and self._total_arrived >= self.config.initial_patients + 2:
            return True
        
        # Done if all patients are effectively stable/improving (no criticals) and no expected dynamic arrivals 
        if self.config.arrival_rate == 0.0 and len(self._patients) > 0:
            if all(p.stability != 'critical' and p.recovery_progress > 0.5 for p in self._patients):
                return True
        return False

    def _update_state_statistics(self) -> None:
        """Refresh running statistics stored in state."""
        total_resolved = self._total_recovered + self._total_deceased
        self._state.survival_rate = (
            self._total_recovered / max(total_resolved, 1)
        )
        # Average recovery among current active patients
        if self._patients:
            self._state.avg_recovery_progress = sum(
                p.recovery_progress for p in self._patients
            ) / len(self._patients)
        else:
            self._state.avg_recovery_progress = 1.0 if self._total_recovered > 0 else 0.0

        if self._patients_ever_treated > 0:
            self._state.avg_wait_time = (
                self._total_wait_before_treatment / self._patients_ever_treated
            )
        elif self._patients:
            # No one treated yet — use current average wait
            self._state.avg_wait_time = sum(
                p.wait_time for p in self._patients
            ) / len(self._patients)
        else:
            self._state.avg_wait_time = 0.0

        if self._resource_utilisation_samples:
            self._state.resource_efficiency = sum(
                self._resource_utilisation_samples
            ) / len(self._resource_utilisation_samples)

    def _make_observation(
        self, reward: float, done: bool, message: str
    ) -> ClinicalObservation:
        """Construct current observation."""
        return ClinicalObservation(
            patients=[p.model_copy() for p in self._patients],
            resources=self._resources.model_copy(),
            time_step=self._state.step_count,
            reward=reward,
            done=done,
            truncated=self._state.step_count >= self.config.max_steps and not done,
            message=message,
            total_patients_treated=self._total_treated,
            total_patients_recovered=self._total_recovered,
            total_patients_deceased=self._total_deceased,
            total_patients_arrived=self._total_arrived,
        )
