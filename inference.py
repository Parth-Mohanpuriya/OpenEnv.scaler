"""
Inference script for the Integrated Clinical Decision Support System.

Uses an OpenAI-compatible LLM (via API_BASE_URL and MODEL_NAME) to make
clinical decisions at each environment step.  Produces structured logging
with [START], [STEP], and [END] markers for reproducibility tracking.

Usage:
    python inference.py --task easy
    python inference.py --task medium
    python inference.py --task hard
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Optional

from env import ClinicalDecisionEnv
from graders import grade_episode
from models import ActionType, ClinicalAction, ClinicalObservation, ResourceType, Stability
from tasks import get_task

# ── Configuration ─────────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("inference")


# ── LLM Agent ─────────────────────────────────────────────────────────────────

def build_system_prompt() -> str:
    return """You are a clinical decision support AI managing a hospital ward.

Your goal is to maximise patient survival and recovery while efficiently using limited resources.

Available actions (respond with JSON):
- {"action_type": "prioritize", "patient_id": <id>}     — Triage/escalate a patient
- {"action_type": "assign_icu", "patient_id": <id>}     — Assign ICU bed
- {"action_type": "assign_ventilator", "patient_id": <id>} — Assign ventilator
- {"action_type": "treat", "patient_id": <id>}           — Start treatment
- {"action_type": "adjust_adherence", "patient_id": <id>} — Improve medication adherence
- {"action_type": "monitor"}                              — Observe without acting

Decision priorities:
1. Treat CRITICAL patients first
2. Assign ICU beds to highest-severity patients
3. Start treatment for untreated patients
4. Improve adherence for patients with low adherence
5. Monitor only when all patients are stable and treated

Respond with ONLY a valid JSON object. No explanation."""


def build_observation_prompt(obs: ClinicalObservation) -> str:
    """Format the observation into a prompt for the LLM."""
    patients_info = []
    for p in obs.patients:
        patients_info.append(
            f"  Patient {p.id}: severity={p.severity:.1f}, "
            f"stability={p.stability.value}, wait={p.wait_time}, "
            f"resource={p.assigned_resource.value}, "
            f"adherence={p.adherence:.2f}, recovery={p.recovery_progress:.2f}, "
            f"treating={p.is_being_treated}"
        )
    patients_str = "\n".join(patients_info) if patients_info else "  (no active patients)"

    return f"""Current Hospital State (step {obs.time_step}):

Patients:
{patients_str}

Resources:
  ICU beds: {obs.resources.available_icu_beds}/{obs.resources.total_icu_beds}
  Ventilators: {obs.resources.available_ventilators}/{obs.resources.total_ventilators}
  Doctors: {obs.resources.available_doctors}/{obs.resources.total_doctors}

Stats: treated={obs.total_patients_treated}, recovered={obs.total_patients_recovered}, deceased={obs.total_patients_deceased}

Choose your next action (JSON only):"""


def call_llm(system_prompt: str, user_prompt: str) -> Optional[str]:
    """Call the LLM via OpenAI-compatible API."""
    try:
        from openai import OpenAI

        client = OpenAI(
            base_url=API_BASE_URL,
            api_key=HF_TOKEN or "dummy",
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"LLM call failed: {e}")
        return None


def parse_llm_action(response: Optional[str]) -> ClinicalAction:
    """Parse the LLM JSON response into a ClinicalAction.

    Falls back to a heuristic if parsing fails.
    """
    if response:
        # Try to extract JSON from the response
        try:
            # Handle markdown code blocks
            text = response
            if "```" in text:
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

            data = json.loads(text)
            action_type = ActionType(data["action_type"])
            patient_id = data.get("patient_id")
            return ClinicalAction(action_type=action_type, patient_id=patient_id)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.debug(f"Failed to parse LLM response: {e}")

    # Fallback: return monitor
    return ClinicalAction(action_type=ActionType.MONITOR)


# ── Heuristic Agent (fallback / baseline) ─────────────────────────────────────

def heuristic_action(obs: ClinicalObservation) -> ClinicalAction:
    """Rule-based agent for baseline performance and LLM fallback.

    Priority order:
    1. Treat untreated critical patients
    2. Assign ICU to critical patients
    3. Treat any untreated high-severity patient
    4. Assign ICU/vent to unresourced patients (by severity)
    5. Improve adherence for treated patients with low adherence
    6. Monitor
    """
    if not obs.patients:
        return ClinicalAction(action_type=ActionType.MONITOR)

    # Sort patients: critical first, then by severity descending
    sorted_patients = sorted(
        obs.patients,
        key=lambda p: (
            0 if p.stability == Stability.CRITICAL else 1,
            -p.severity,
        ),
    )

    # ── Phase 1: Emergency – treat untreated critical patients ──
    for patient in sorted_patients:
        if (
            patient.stability == Stability.CRITICAL
            and not patient.is_being_treated
            and obs.resources.available_doctors > 0
        ):
            return ClinicalAction(
                action_type=ActionType.TREAT, patient_id=patient.id
            )

    # ── Phase 2: Assign ICU to critical patients without resources ──
    for patient in sorted_patients:
        if (
            patient.stability == Stability.CRITICAL
            and patient.assigned_resource == ResourceType.NONE
            and obs.resources.available_icu_beds > 0
        ):
            return ClinicalAction(
                action_type=ActionType.ASSIGN_ICU, patient_id=patient.id
            )

    # ── Phase 3: Treat ALL untreated patients (by severity) ──
    for patient in sorted_patients:
        if not patient.is_being_treated and obs.resources.available_doctors > 0:
            return ClinicalAction(
                action_type=ActionType.TREAT, patient_id=patient.id
            )

    # ── Phase 4: Assign ICU beds to high-severity unresourced patients ──
    for patient in sorted_patients:
        if (
            patient.assigned_resource == ResourceType.NONE
            and obs.resources.available_icu_beds > 0
        ):
            return ClinicalAction(
                action_type=ActionType.ASSIGN_ICU, patient_id=patient.id
            )

    # ── Phase 5: Assign ventilators to remaining unresourced patients ──
    for patient in sorted_patients:
        if (
            patient.assigned_resource == ResourceType.NONE
            and obs.resources.available_ventilators > 0
        ):
            return ClinicalAction(
                action_type=ActionType.ASSIGN_VENTILATOR, patient_id=patient.id
            )

    # ── Phase 6: Improve adherence for patients with low adherence ──
    low_adherence = [
        p for p in sorted_patients
        if p.adherence < 0.7 and p.is_being_treated
    ]
    if low_adherence:
        worst = min(low_adherence, key=lambda p: p.adherence)
        return ClinicalAction(
            action_type=ActionType.ADJUST_ADHERENCE,
            patient_id=worst.id,
        )

    # ── Phase 7: Boost adherence for any patient not yet at max ──
    below_max = [p for p in sorted_patients if p.adherence < 0.95]
    if below_max:
        worst = min(below_max, key=lambda p: p.adherence)
        return ClinicalAction(
            action_type=ActionType.ADJUST_ADHERENCE,
            patient_id=worst.id,
        )

    return ClinicalAction(action_type=ActionType.MONITOR)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_episode(task_level: str, use_llm: bool = True) -> float:
    """Run a single episode and return the composite score."""
    config = get_task(task_level)
    env = ClinicalDecisionEnv(task_config=config)

    system_prompt = build_system_prompt()

    # ── [START] ──
    print(f"[START] task={task_level} max_steps={config.max_steps}")
    obs = env.reset()
    print(
        f"[START] Initial patients={len(obs.patients)} "
        f"resources=ICU:{obs.resources.available_icu_beds} "
        f"VENT:{obs.resources.available_ventilators} "
        f"DOC:{obs.resources.available_doctors}"
    )

    step_num = 0
    while not obs.done:
        # Decide action
        if use_llm and HF_TOKEN:
            user_prompt = build_observation_prompt(obs)
            llm_response = call_llm(system_prompt, user_prompt)
            action = parse_llm_action(llm_response)
            # If LLM gave monitor but there are critical patients, override
            if action.action_type == ActionType.MONITOR and any(
                p.stability == Stability.CRITICAL for p in obs.patients
            ):
                action = heuristic_action(obs)
        else:
            action = heuristic_action(obs)

        obs = env.step(action)
        step_num += 1

        # ── [STEP] ──
        print(
            f"[STEP] step={step_num} action={action.action_type.value} "
            f"patient_id={action.patient_id} reward={obs.reward:.2f} "
            f"patients_active={len(obs.patients)} "
            f"recovered={obs.total_patients_recovered} "
            f"deceased={obs.total_patients_deceased}"
        )

    # ── [END] ──
    final_state = env.state()
    composite_score, grades = grade_episode(final_state, obs)

    print(f"[END] Episode complete after {step_num} steps.")
    print(f"[END] Total reward: {final_state.total_reward:.2f}")
    for g in grades:
        print(f"[END]   {g.label}: {g.score:.4f} ({g.details})")
    print(f"[END] Composite score: {composite_score:.4f}")

    return composite_score


def main():
    parser = argparse.ArgumentParser(
        description="Run clinical decision support inference."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="medium",
        choices=["easy", "medium", "hard"],
        help="Task difficulty level",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use heuristic agent only (skip LLM calls)",
    )
    args = parser.parse_args()

    use_llm = not args.no_llm
    if use_llm and not HF_TOKEN:
        logger.warning(
            "HF_TOKEN not set – falling back to heuristic agent. "
            "Set HF_TOKEN to use the LLM agent."
        )
        use_llm = False

    score = run_episode(args.task, use_llm=use_llm)
    print(f"\n{'='*50}")
    print(f"  Final Score ({args.task}): {score:.4f}")
    print(f"{'='*50}\n")

    return score


if __name__ == "__main__":
    main()
