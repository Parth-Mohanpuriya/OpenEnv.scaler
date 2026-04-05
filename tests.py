"""
Testing Utilities for the OpenEnv Hackathon Project.
"""

import sys
import random
import traceback
from env import ClinicalDecisionEnv
from tasks import get_task
from models import ClinicalAction, ActionType

def verify_environment(task_level="hard"):
    print(f"=== Verifying Environment Logic [{task_level}] ===")
    config = get_task(task_level)
    env = ClinicalDecisionEnv(config)
    obs = env.reset()
    
    steps_taken = 0
    try:
        while not obs.done and steps_taken < 10:
            action_type = random.choice(list(ActionType))
            patient_id = None
            if obs.patients and action_type != ActionType.MONITOR:
                patient_id = random.choice(obs.patients).id
                
            action = ClinicalAction(action_type=action_type, patient_id=patient_id)
            obs = env.step(action)
            
            if not (0.0 <= obs.reward <= 1.0):
                print(f"[FAIL] Reward out of bounds: {obs.reward}")
                return False
                
            steps_taken += 1
            
        print(f"\\n[SUCCESS] Environment stepped exactly as expected.")
        print(f"Done trigger valid: {obs.done}")
        return True
    except Exception as e:
        print(f"[ERROR] Exception during step(): {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    verify_environment("easy")
    verify_environment("hard")
