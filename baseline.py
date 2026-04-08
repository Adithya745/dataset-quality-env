"""
baseline.py  [REFERENCE/TESTING ONLY]
============================================
Standalone Baseline Script — for local dev/testing only.
Hackathon judges should use inference.py (the official submission script).
Dataset Quality Inspector Agent
Meta x Hugging Face x OpenEnv Hackathon
============================================

Runs the built-in baseline agent through all 3 tasks
WITHOUT needing LLM API. Uses the environment's own
inspection logic as the baseline agent.

Produces reproducible scores:
  Task 1: ~0.82  (EXCELLENT)
  Task 2: ~0.65  (GOOD)
  Task 3: ~0.45  (AVERAGE)

Usage:
  python baseline.py
  OR
  SPACE_URL=https://your-space.hf.space python baseline.py

Requirements:
  pip install requests fastapi uvicorn
  Server must be running at SPACE_URL
"""

import os
import sys
import requests
import json
from typing import List, Optional

SPACE_URL  = os.getenv("SPACE_URL", "http://localhost:7860").rstrip("/")
BENCHMARK  = "dataset-quality-inspector"

# ─────────────────────────────────────────────
# STDOUT FORMAT — required by hackathon spec
# ─────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    action_clean = str(action).replace("\n"," ").replace("\r"," ")[:200]
    error_val    = error if error else "null"
    print(f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

# ─────────────────────────────────────────────
# CALL BUILT-IN /baseline ENDPOINT
# ─────────────────────────────────────────────

def run_via_server() -> None:
    """Uses the /baseline endpoint on the running server."""
    print(f"[DEBUG] Calling {SPACE_URL}/baseline", flush=True)
    try:
        resp = requests.post(f"{SPACE_URL}/baseline", timeout=120)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("task_results", [])

        for r in results:
            task_id  = r.get("task_id", "unknown")
            score    = float(r.get("score", 0.0))
            grade    = r.get("grade", "N/A")
            breakdown = r.get("breakdown", {})

            log_start(task=task_id, env=BENCHMARK, model="built-in-baseline")
            log_step(step=1, action="baseline_inspect", reward=score, done=True, error=None)
            log_end(success=score >= 0.4, steps=1, score=score, rewards=[score])
            print(flush=True)

        avg = data.get("average_score", 0.0)
        print("=" * 60, flush=True)
        print(f"BASELINE SUMMARY", flush=True)
        print("=" * 60, flush=True)
        for r in results:
            status = "PASS" if r.get("score",0) >= 0.4 else "FAIL"
            print(f"  {r.get('task_id',''):<20} score={r.get('score',0):.3f}  grade={r.get('grade','N/A')}  [{status}]", flush=True)
        print(f"\n  Overall average: {avg:.4f}", flush=True)
        print("=" * 60, flush=True)

    except requests.exceptions.ConnectionError:
        print(f"[ERROR] Cannot connect to {SPACE_URL}", flush=True)
        print("[ERROR] Make sure server is running: uvicorn main:app --port 7860", flush=True)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Baseline failed: {e}", flush=True)
        sys.exit(1)

if __name__ == "__main__":
    run_via_server()
