"""
my_env.py
============================================
OpenEnv Python SDK Class
Dataset Quality Inspector Agent
============================================

Implements the full OpenEnv spec:
  - Typed Pydantic Observation, Action, Reward models
  - reset()  → returns initial Observation
  - step()   → returns Observation, reward, done, info
  - state()  → returns current state
"""

import os
import json
import requests
from typing import Optional, Dict, Any, List, Tuple
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────
# TYPED PYDANTIC MODELS
# Required by OpenEnv spec
# ─────────────────────────────────────────────

class Observation(BaseModel):
    """What the agent sees at each step."""
    task_id:      str                    = Field(..., description="Task identifier")
    dataset:      Dict[str, Any]         = Field(..., description="Dataset to inspect")
    instructions: str                    = Field(..., description="What agent must do")
    turn:         int                    = Field(..., description="Current turn number")
    max_turns:    int                    = Field(..., description="Max turns allowed")
    user_url:     Optional[str]          = Field(None, description="HF dataset URL")
    context:      Optional[Dict[str, Any]] = Field(None, description="Extra context")

    class Config:
        json_schema_extra = {
            "example": {
                "task_id":      "task1_easy",
                "dataset":      {"dataset_name": "imdb", "license": ""},
                "instructions": "Inspect metadata for missing fields.",
                "turn":         1,
                "max_turns":    1,
                "user_url":     "https://huggingface.co/datasets/imdb"
            }
        }


class Action(BaseModel):
    """What the agent sends back."""
    task_id:          str            = Field(..., description="Task identifier")
    quality_score:    float          = Field(..., ge=0.0, le=1.0, description="Quality rating 0.0-1.0")
    verdict:          str            = Field(..., description="Agent verdict")
    recommendation:   str            = Field(..., description="What to fix")

    # Task 1 fields
    missing_fields:   Optional[List[str]]            = Field(None, description="Missing metadata fields")
    issues_found:     Optional[List[Dict[str, Any]]] = Field(None, description="Detailed issues")
    severity_summary: Optional[Dict[str, int]]       = Field(None, description="Issue counts by severity")

    # Task 2 fields
    issue_summary:    Optional[Dict[str, int]]       = Field(None, description="Issue counts by type")
    total_issues:     Optional[int]                  = Field(None, description="Total issue count")
    recommendations:  Optional[List[str]]            = Field(None, description="Fix recommendations")

    # Task 3 fields
    turn_response:    Optional[str]          = Field(None, description="Analysis for this turn")
    audit_report:     Optional[Dict[str, Any]] = Field(None, description="Final audit report (turn 5)")

    class Config:
        json_schema_extra = {
            "example": {
                "task_id":        "task1_easy",
                "missing_fields": ["license", "task_type"],
                "quality_score":  0.45,
                "verdict":        "incomplete",
                "recommendation": "Add license urgently"
            }
        }


class Reward(BaseModel):
    """What the environment returns after each step."""
    score:     float                    = Field(..., ge=0.0, le=1.0, description="Step score 0.0-1.0")
    breakdown: Dict[str, float]         = Field(..., description="Score per criterion")
    feedback:  Dict[str, List[str]]     = Field(..., description="Good and missed items")
    done:      bool                     = Field(..., description="Episode finished?")
    task_id:   str                      = Field(..., description="Task identifier")
    grade:     Optional[str]            = Field(None, description="EXCELLENT/GOOD/AVERAGE/POOR")
    comment:   Optional[str]            = Field(None, description="Human readable comment")

    class Config:
        json_schema_extra = {
            "example": {
                "score":     0.75,
                "breakdown": {"missing_fields_detection": 0.32},
                "feedback":  {"good": ["Found license"], "missed": ["Missed citation"]},
                "done":      True,
                "task_id":   "task1_easy",
                "grade":     "GOOD",
                "comment":   "Good job but missed some things."
            }
        }


class StepResult(BaseModel):
    """Full result from one step."""
    observation: Optional[Observation] = Field(None, description="Next observation (if not done)")
    reward:      float                  = Field(..., description="Reward for this step")
    done:        bool                   = Field(..., description="Episode finished?")
    info:        Dict[str, Any]         = Field(default_factory=dict, description="Extra info")


# ─────────────────────────────────────────────
# OPENENV ENVIRONMENT CLASS
# ─────────────────────────────────────────────

class DatasetQualityEnv:
    """
    OpenEnv environment for Dataset Quality Inspection.

    Implements:
      reset()  → Observation
      step()   → Observation, reward, done, info
      state()  → dict

    Usage:
      env = DatasetQualityEnv(space_url="https://yourspace.hf.space")
      obs = env.reset("task1_easy", "https://huggingface.co/datasets/imdb")
      obs, reward, done, info = env.step(action)
      current = env.state()
    """

    def __init__(self, space_url: Optional[str] = None):
        self.space_url = (space_url or os.getenv("SPACE_URL", "http://localhost:7860")).rstrip("/")
        self._current_obs  = None
        self._episode_done = False
        self._step_count   = 0
        self._rewards      = []

    # ─────────────────────────────────────────
    # reset() — Start new episode
    # ─────────────────────────────────────────

    def reset(self, task_id: str, user_url: Optional[str] = None) -> Observation:
        """
        Starts a new episode.

        Args:
            task_id:  "task1_easy" / "task2_medium" / "task3_hard"
            user_url: HuggingFace dataset URL (optional)

        Returns:
            Observation — initial observation
        """
        resp = requests.post(
            f"{self.space_url}/reset",
            json={"task_id": task_id, "user_url": user_url},
            timeout=60
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("error"):
            raise ValueError(data.get("message", "Reset failed"))

        # Build typed Observation
        obs = Observation(
            task_id      = data.get("task_id", task_id),
            dataset      = data.get("dataset", {}),
            instructions = data.get("instructions", ""),
            turn         = data.get("turn", 1),
            max_turns    = data.get("max_turns", 1),
            user_url     = data.get("user_url", user_url),
            context      = data.get("context")
        )

        self._current_obs  = obs
        self._episode_done = False
        self._step_count   = 0
        self._rewards      = []

        return obs

    # ─────────────────────────────────────────
    # step() — Send action, get reward
    # ─────────────────────────────────────────

    def step(self, action: Action) -> Tuple[Optional[Observation], float, bool, Dict]:
        """
        Sends agent action and returns reward.

        Args:
            action: Action — typed action from agent

        Returns:
            (observation, reward, done, info)
            observation: next Observation (None if done)
            reward:      float 0.0 to 1.0
            done:        bool
            info:        dict with extra info
        """
        if self._episode_done:
            raise RuntimeError("Episode is done. Call reset() first.")

        action_dict = action.model_dump(exclude_none=True)

        resp = requests.post(
            f"{self.space_url}/step",
            json={"action": action_dict},
            timeout=60
        )
        resp.raise_for_status()
        data = resp.json()

        reward = float(data.get("score", data.get("cumulative_score", 0.0)))
        done   = bool(data.get("done", True))

        self._step_count += 1
        self._rewards.append(reward)
        self._episode_done = done

        # Build next observation if episode continues
        next_obs = None
        if not done and "next_observation" in data:
            next_obs_data = data["next_observation"]
            next_obs = Observation(
                task_id      = next_obs_data.get("task_id", action.task_id),
                dataset      = next_obs_data.get("dataset", {}),
                instructions = next_obs_data.get("instructions", ""),
                turn         = next_obs_data.get("turn", self._step_count + 1),
                max_turns    = next_obs_data.get("max_turns", 5),
                user_url     = self._current_obs.user_url if self._current_obs else None
            )

        info = {
            "episode_number": data.get("episode_number", 0),
            "grade":          data.get("grade"),
            "comment":        data.get("comment"),
            "breakdown":      data.get("breakdown", {}),
            "feedback":       data.get("feedback", {}),
            "step_count":     self._step_count
        }

        return next_obs, reward, done, info

    # ─────────────────────────────────────────
    # state() — Current episode state
    # ─────────────────────────────────────────

    def state(self) -> Dict[str, Any]:
        """
        Returns current episode state.

        Returns:
            dict with current_task, turn, score_so_far, done, etc.
        """
        resp = requests.get(f"{self.space_url}/state", timeout=30)
        resp.raise_for_status()
        return resp.json()

    # ─────────────────────────────────────────
    # Helper properties
    # ─────────────────────────────────────────

    @property
    def is_done(self) -> bool:
        return self._episode_done

    @property
    def total_reward(self) -> float:
        return sum(self._rewards)

    @property
    def step_count(self) -> int:
        return self._step_count

    def get_tasks(self) -> List[Dict]:
        """Returns list of all available tasks."""
        resp = requests.get(f"{self.space_url}/tasks", timeout=30)
        resp.raise_for_status()
        return resp.json().get("tasks", [])

    def close(self):
        """Clean up (no-op for HTTP environments)."""
        pass


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    space_url = os.getenv("SPACE_URL", "http://localhost:7860")
    print(f"Testing DatasetQualityEnv against: {space_url}")
    print("=" * 50)

    env = DatasetQualityEnv(space_url=space_url)

    # Test get_tasks
    print("\n1. get_tasks()")
    try:
        tasks = env.get_tasks()
        for t in tasks:
            print(f"   {t['task_id']:<20} | {t['difficulty']}")
        print("   OK!")
    except Exception as e:
        print(f"   FAILED: {e}")

    # Test reset
    print("\n2. reset() — task1_easy")
    try:
        obs = env.reset("task1_easy", "https://huggingface.co/datasets/imdb")
        print(f"   task_id:   {obs.task_id}")
        print(f"   dataset:   {obs.dataset.get('dataset_name')}")
        print(f"   turn:      {obs.turn} of {obs.max_turns}")
        print(f"   OK!")
    except Exception as e:
        print(f"   FAILED: {e}")
        sys.exit(1)

    # Test step
    print("\n3. step() — task1_easy")
    try:
        action = Action(
            task_id        = "task1_easy",
            missing_fields = ["license", "task_type", "column_descriptions"],
            issues_found   = [
                {"field": "license",             "issue": "Missing", "severity": "critical", "reason": "Cannot use without license"},
                {"field": "task_type",           "issue": "Missing", "severity": "high",     "reason": "Unknown task type"},
                {"field": "column_descriptions", "issue": "Missing", "severity": "high",     "reason": "No column info"}
            ],
            quality_score    = 0.50,
            severity_summary = {"critical": 1, "high": 2, "medium": 0, "low": 0},
            recommendation   = "Add license urgently. Specify task_type and column_descriptions.",
            verdict          = "incomplete"
        )
        next_obs, reward, done, info = env.step(action)
        print(f"   reward:  {reward}")
        print(f"   done:    {done}")
        print(f"   grade:   {info.get('grade')}")
        print(f"   OK!")
    except Exception as e:
        print(f"   FAILED: {e}")

    # Test state
    print("\n4. state()")
    try:
        s = env.state()
        for k, v in s.items():
            print(f"   {k:<20}: {v}")
        print("   OK!")
    except Exception as e:
        print(f"   FAILED: {e}")

    print("\n" + "=" * 50)
    print("All tests done!")
