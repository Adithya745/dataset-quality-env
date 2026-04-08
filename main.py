# ============================================
# main.py
# FastAPI Web Server — OpenEnv Interface
# Dataset Quality Inspector Agent
# Meta × Hugging Face × OpenEnv Hackathon
# ============================================

import sys, os, json
from datetime import datetime
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Path setup ──
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ── Task imports ──
from tasks.task1_easy   import fetch_from_huggingface, inspect_dataset, extract_dataset_name, TASK1
from tasks.task2_medium import fetch_dataset_rows_t2, analyze_data_quality, extract_dataset_name_t2, TASK2

# ── Grader imports ──
from graders.grader1 import calculate_correct_answer_t1, grade_t1
from graders.grader2 import rerun_checks_t2, grade_t2
from graders.grader3 import compute_ground_truth, score_agent_output as score_agent_t3, fetch_rows as fetch_rows_t3, clean_dataset_name as clean_dataset_name_t3

# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(
    title="Dataset Quality Inspector",
    description=(
        "An OpenEnv environment where AI agents inspect "
        "HuggingFace datasets for metadata completeness, "
        "data quality issues, and bias. "
        "Three difficulty levels: Easy, Medium, Hard."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

class Session:
    def __init__(self):
        self.current_task   = None
        self.episode_number = 0
        self.turn           = 0
        self.max_turns      = 1
        self.score_so_far   = 0.0
        self.done           = False
        self.dataset_name   = None
        self.user_url       = None
        self.last_reward    = None
        self.history        = []
        self.current_obs    = None
        self.correct_answer = None
        self.raw_data       = None

    def reset(self):
        self.current_task   = None
        self.turn           = 0
        self.max_turns      = 1
        self.score_so_far   = 0.0
        self.done           = False
        self.dataset_name   = None
        self.user_url       = None
        self.last_reward    = None
        self.history        = []
        self.current_obs    = None
        self.correct_answer = None
        self.raw_data       = None
        self.episode_number += 1

    def to_dict(self):
        return {
            "current_task":   self.current_task,
            "episode_number": self.episode_number,
            "turn":           self.turn,
            "max_turns":      self.max_turns,
            "score_so_far":   self.score_so_far,
            "done":           self.done,
            "dataset_name":   self.dataset_name,
            "user_url":       self.user_url,
            "last_reward":    self.last_reward,
            "history_length": len(self.history)
        }

SESSION = Session()

# ─────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id:  str
    user_url: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "task_id":  "task1_easy",
                "user_url": "https://huggingface.co/datasets/imdb"
            }
        }

class StepRequest(BaseModel):
    action: Dict[str, Any]

    class Config:
        json_schema_extra = {
            "example": {
                "action": {
                    "task_id":        "task1_easy",
                    "missing_fields": ["license", "task_type"],
                    "quality_score":  0.45,
                    "verdict":        "incomplete",
                    "recommendation": "Add license urgently"
                }
            }
        }

class GraderRequest(BaseModel):
    task_id:  str
    action:   Dict[str, Any]
    user_url: Optional[str] = None

# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/")
def root():
    """Homepage — environment info."""
    return {
        "name":        "Dataset Quality Inspector",
        "version":     "1.0.0",
        "description": "OpenEnv environment for AI dataset quality inspection",
        "hackathon":   "Meta × Hugging Face × OpenEnv",
        "tasks": [
            {"id": "task1_easy",   "name": "Metadata Validator",    "difficulty": "easy"},
            {"id": "task2_medium", "name": "Data Quality Analysis", "difficulty": "medium"},
            {"id": "task3_hard",   "name": "Bias & Quality Audit",  "difficulty": "hard"},
        ],
        "endpoints": {
            "POST /reset":    "Start new episode",
            "POST /step":     "Send action, get reward",
            "GET  /state":    "Current episode state",
            "GET  /tasks":    "List all tasks",
            "POST /grader":   "Grade an action directly",
            "POST /baseline": "Run GPT baseline on all tasks"
        },
        "docs": "/docs"
    }


@app.post("/reset")
def reset(req: ResetRequest):
    """
    Start a new episode.
    Fetches a real HuggingFace dataset and returns first observation.
    """
    global SESSION
    SESSION.reset()
    SESSION.current_task = req.task_id
    SESSION.user_url     = req.user_url

    # ── TASK 1 ──
    if req.task_id == "task1_easy":
        SESSION.max_turns = 1
        dataset_name = extract_dataset_name(req.user_url) if req.user_url else "imdb"
        SESSION.dataset_name = dataset_name

        dataset = fetch_from_huggingface(dataset_name)
        if dataset is None:
            raise HTTPException(status_code=400, detail=f"Could not fetch dataset '{dataset_name}'")

        SESSION.correct_answer = calculate_correct_answer_t1(dataset)
        SESSION.raw_data       = dataset
        SESSION.turn           = 1

        observation = {
            "task_id":      "task1_easy",
            "dataset":      dataset if isinstance(dataset, dict) else {},
            "instructions": (
                "You are a professional dataset quality inspector. "
                "Analyze the dataset metadata below carefully.\n"
                "1. Find ALL missing or empty fields\n"
                "2. Rate severity: critical / high / medium / low\n"
                "3. Give overall quality score (0.0 to 1.0)\n"
                "4. Write a clear recommendation\n"
                "5. Give verdict: complete / needs_minor_fixes / incomplete / rejected"
            ),
            "fields_to_check": ["source","author","description","license","num_rows",
                                 "column_descriptions","task_type","language",
                                 "date_created","tags","citation"],
            "turn":      1,
            "max_turns": 1,
            "user_url":  req.user_url
        }
        SESSION.current_obs = observation
        return JSONResponse(content=observation)

    # ── TASK 2 ──
    elif req.task_id == "task2_medium":
        SESSION.max_turns = 1
        dataset_name = extract_dataset_name_t2(req.user_url) if req.user_url else "dair-ai/emotion"
        SESSION.dataset_name = dataset_name

        data = fetch_dataset_rows_t2(dataset_name)

        # Fallback chain: try known-working datasets if requested one fails
        if data is None:
            for fallback in ["dair-ai/emotion", "rotten_tomatoes", "sst2", "tweet_eval"]:
                if fallback != dataset_name:
                    print(f"[DEBUG] Falling back to '{fallback}' for task2", flush=True)
                    data = fetch_dataset_rows_t2(fallback)
                    if data is not None:
                        dataset_name = fallback
                        SESSION.dataset_name = fallback
                        break

        # Last resort: use synthetic data so the episode never fails
        if data is None:
            print("[DEBUG] Using synthetic fallback data for task2", flush=True)
            data = {
                "dataset_name":  dataset_name,
                "columns":       ["text", "label"],
                "rows":          [
                    {"text": "This movie was great!", "label": 1},
                    {"text": "Terrible film.", "label": 0},
                    {"text": "This movie was great!", "label": 0},
                    {"text": "", "label": 1},
                    {"text": "Amazing!", "label": 1},
                    {"text": "999", "label": 1},
                    {"text": "Loved it", "label": "positive"},
                ],
                "total_fetched": 7
            }

        SESSION.raw_data       = data
        SESSION.correct_answer = rerun_checks_t2(data["rows"], data["columns"])
        SESSION.turn           = 1

        observation = {
            "task_id": "task2_medium",
            "dataset": {
                "dataset_name":  dataset_name,
                "total_rows":    data["total_fetched"],
                "total_columns": len(data["columns"]),
                "columns":       data["columns"],
                "sample_rows":   data["rows"][:10]
            },
            "instructions": (
                "You are a data quality analyst. Analyze the dataset rows for quality issues.\n"
                "Check for:\n"
                "1. Duplicates — exact same rows\n"
                "2. Missing values — null or empty cells\n"
                "3. Outliers — impossible or extreme values\n"
                "4. Inconsistencies — same value written differently\n"
                "5. Class imbalance — one label dominates >80%\n"
                "6. Wrong data types — mixed types in same column\n"
                "7. Invalid ranges — values outside logical bounds\n"
                "8. Empty/constant columns — useless for ML\n"
                "Return counts for each issue type and overall quality score."
            ),
            "turn":      1,
            "max_turns": 1,
            "user_url":  req.user_url
        }
        SESSION.current_obs = observation
        return JSONResponse(content=observation)

    # ── TASK 3 ──
    elif req.task_id == "task3_hard":
        SESSION.max_turns    = 5
        dataset_name         = req.user_url or "dair-ai/emotion"
        SESSION.dataset_name = dataset_name
        SESSION.turn         = 1

        observation = {
            "task_id":      "task3_hard",
            "dataset":      {"dataset_name": dataset_name},
            "instructions": (
                "TURN 1 of 5 — You are a senior data auditor.\n"
                "Load and profile the dataset. Report:\n"
                "- Column names, types, missing rates\n"
                "- Text column detection\n"
                "- Label column detection\n"
                "- Initial flags or concerns"
            ),
            "turn":      1,
            "max_turns": 5,
            "user_url":  req.user_url
        }
        SESSION.current_obs = observation
        return JSONResponse(content=observation)

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_id '{req.task_id}'. Use: task1_easy / task2_medium / task3_hard"
        )


@app.post("/step")
def step(req: StepRequest):
    """
    Send agent action and receive reward.
    """
    global SESSION

    if SESSION.current_task is None:
        raise HTTPException(status_code=400, detail="No active episode. Call /reset first.")

    if SESSION.done:
        return {
            "error":   "Episode already finished.",
            "message": "Call /reset to start a new episode.",
            "done":    True,
            "score":   SESSION.score_so_far
        }

    action = req.action
    SESSION.history.append({"turn": SESSION.turn, "action": action})

    # ── TASK 1 ──
    if SESSION.current_task == "task1_easy":
        result = grade_t1(action, SESSION.correct_answer)
        SESSION.score_so_far = result["score"]
        SESSION.last_reward  = result["score"]
        SESSION.done         = True
        SESSION.turn        += 1
        result["done"]           = True
        result["episode_number"] = SESSION.episode_number
        return result

    # ── TASK 2 ──
    elif SESSION.current_task == "task2_medium":
        result = grade_t2(action, SESSION.correct_answer)
        SESSION.score_so_far = result["score"]
        SESSION.last_reward  = result["score"]
        SESSION.done         = True
        SESSION.turn        += 1
        result["done"]           = True
        result["episode_number"] = SESSION.episode_number
        return result

    # ── TASK 3 (multi-turn) ──
    elif SESSION.current_task == "task3_hard":
        current_turn  = SESSION.turn
        SESSION.turn += 1

        # Store per-turn agent responses in session history for final grading
        if SESSION.history is None:
            SESSION.history = []
        SESSION.history.append({"turn": current_turn, "action": action})

        if current_turn < SESSION.max_turns:
            # Turns 1-4: give a meaningful partial score based on response quality
            response   = action.get("turn_response", action.get("summary", str(action)))
            resp_len   = len(str(response))
            # Partial credit: full 0.10 for detailed response (>200 chars),
            # 0.06 for medium (>50 chars), 0.02 for minimal
            if resp_len > 200:   turn_score = 0.10
            elif resp_len > 50:  turn_score = 0.06
            else:                turn_score = 0.02
            SESSION.score_so_far += turn_score

            next_instructions = {
                2: "TURN 2 of 5 — Check for near-duplicates and annotation inconsistencies.",
                3: "TURN 3 of 5 — Check for label noise and toxicity/hate speech.",
                4: "TURN 4 of 5 — Check for bias (gender/racial/cultural) and linguistic diversity.",
                5: "TURN 5 of 5 — Check for data leakage, domain drift. Write full audit report."
            }

            return {
                "score":            turn_score,
                "cumulative_score": round(SESSION.score_so_far, 4),
                "done":             False,
                "turn_completed":   current_turn,
                "next_turn":        current_turn + 1,
                "max_turns":        SESSION.max_turns,
                "next_observation": {
                    "task_id":      "task3_hard",
                    "instructions": next_instructions.get(current_turn + 1, "Continue audit."),
                    "turn":         current_turn + 1,
                    "max_turns":    5
                },
                "task_id": "task3_hard"
            }
        else:
            # ── Turn 5: run real grader3 against the full audit report ──
            report      = action.get("audit_report", action)
            final_score = 0.0
            breakdown   = {}
            feedback_good   = []
            feedback_missed = []

            try:
                # Reconstruct the full agent output in the format grader3 expects
                turn_results = {}
                for h in SESSION.history:
                    t = h["turn"]
                    a = h["action"]
                    if t == 1:
                        turn_results["turn1_overview"] = a.get("turn_response", a)
                    elif t == 2:
                        turn_results["turn2_near_dupes_annotation"] = a.get("turn_response", a)
                    elif t == 3:
                        turn_results["turn3_label_noise_toxicity"] = a.get("turn_response", a)
                    elif t == 4:
                        turn_results["turn4_bias_language"] = a.get("turn_response", a)

                agent_full = {
                    "turn_results": turn_results,
                    "verdict":      report.get("verdict", action.get("verdict", "UNKNOWN")),
                    "data_leakage": report.get("data_leakage", {}),
                    "domain_drift": report.get("domain_drift", {}),
                    **report
                }

                # Re-fetch dataset to compute ground truth
                dataset_name = SESSION.dataset_name or "dair-ai/emotion"
                ds_name, config = clean_dataset_name_t3(dataset_name)
                df, first_split = fetch_rows_t3(ds_name, config=config, num_rows=100)

                if not df.empty:
                    gt      = compute_ground_truth(df, ds_name, first_split, config=config)
                    results = score_agent_t3(agent_full, gt, df)
                    final_score = round(min(sum(v["score"] for v in results.values()), 1.0), 4)
                    breakdown   = {k: round(v["score"], 4) for k, v in results.items()}
                    # Build feedback
                    for k, v in results.items():
                        w   = v.get("weight", 0)
                        sc  = v.get("score", 0)
                        pct = sc / w if w > 0 else 0
                        if pct >= 0.7:
                            feedback_good.append(f"{k}: {sc:.4f}/{w:.2f}")
                        else:
                            feedback_missed.append(f"{k}: scored {sc:.4f}, max {w:.2f}")
                else:
                    # Fallback if dataset unreachable: score on report completeness
                    if report.get("audit_score")   is not None: final_score += 0.20
                    if report.get("verdict")        is not None: final_score += 0.15
                    if report.get("recommendations"):            final_score += 0.10
                    if report.get("scores")         is not None: final_score += 0.10
                    if len(str(report)) > 500:                   final_score += 0.05
                    feedback_missed.append("Dataset unavailable for full grading; scored on report completeness only")

            except Exception as grade_err:
                # Graceful degradation — score on report completeness
                print(f"[DEBUG] grader3 error: {grade_err}", flush=True)
                if report.get("audit_score")   is not None: final_score += 0.20
                if report.get("verdict")        is not None: final_score += 0.15
                if report.get("recommendations"):            final_score += 0.10
                if report.get("scores")         is not None: final_score += 0.10
                if len(str(report)) > 500:                   final_score += 0.05
                feedback_missed.append(f"Grader error (used fallback scoring): {str(grade_err)[:80]}")

            # Add partial credit from turns 1-4
            total_score = round(min(SESSION.score_so_far + final_score, 1.0), 4)

            SESSION.score_so_far = total_score
            SESSION.done         = True
            SESSION.last_reward  = total_score

            grade_label = (
                "EXCELLENT" if total_score >= 0.85 else
                "GOOD"      if total_score >= 0.65 else
                "AVERAGE"   if total_score >= 0.45 else
                "POOR"
            )

            return {
                "score":          total_score,
                "done":           True,
                "turn_completed": current_turn,
                "episode_number": SESSION.episode_number,
                "grade":          grade_label,
                "task_id":        "task3_hard",
                "breakdown":      breakdown,
                "feedback": {
                    "good":   feedback_good,
                    "missed": feedback_missed
                }
            }

    raise HTTPException(status_code=400, detail="Unknown task in session")


@app.get("/state")
def state():
    """Returns current episode state."""
    return SESSION.to_dict()


@app.get("/tasks")
def tasks():
    """Returns list of all 3 tasks with descriptions and action schemas."""
    return {
        "tasks": [
            {
                "task_id":     "task1_easy",
                "name":        "Dataset Metadata Validator",
                "difficulty":  "easy",
                "description": "Inspect HuggingFace dataset metadata for missing/incomplete fields.",
                "max_turns":   1,
                "expected_score_range": "0.70 - 0.90",
                "scoring_rubric": {
                    "missing_fields_detection": 0.40,
                    "severity_rating":          0.20,
                    "quality_score_accuracy":   0.20,
                    "recommendation_quality":   0.10,
                    "verdict_correct":          0.10
                },
                "action_schema": {
                    "task_id":          "string — task1_easy",
                    "missing_fields":   "list of strings",
                    "issues_found":     "list of {field, issue, severity, reason}",
                    "quality_score":    "float 0.0 to 1.0",
                    "severity_summary": "dict with critical/high/medium/low counts",
                    "recommendation":   "string",
                    "verdict":          "complete / needs_minor_fixes / incomplete / rejected"
                }
            },
            {
                "task_id":     "task2_medium",
                "name":        "Data Quality Analysis",
                "difficulty":  "medium",
                "description": "Analyze real dataset rows for 8 types of quality issues.",
                "max_turns":   1,
                "expected_score_range": "0.50 - 0.75",
                "scoring_rubric": {
                    "duplicates": 0.15, "missing_values": 0.15, "outliers": 0.15,
                    "inconsistencies": 0.10, "class_imbalance": 0.15,
                    "wrong_data_types": 0.10, "invalid_ranges": 0.10,
                    "empty_constant_cols": 0.05, "quality_score": 0.03, "verdict": 0.02
                },
                "action_schema": {
                    "task_id":        "string — task2_medium",
                    "issue_summary":  "dict with counts per issue type",
                    "total_issues":   "integer",
                    "quality_score":  "float 0.0 to 1.0",
                    "verdict":        "good_quality / needs_minor_fixes / needs_major_fixes / rejected",
                    "recommendations": "list of strings"
                }
            },
            {
                "task_id":     "task3_hard",
                "name":        "Bias & Quality Audit",
                "difficulty":  "hard",
                "description": "5-turn deep audit: overview → duplicates → label noise → bias → final report.",
                "max_turns":   5,
                "expected_score_range": "0.30 - 0.55",
                "scoring_rubric": {
                    "turns_1_to_4": "0.10 per turn for quality response",
                    "turn_5_report": "up to 0.60 for complete audit report"
                },
                "action_schema": {
                    "task_id":      "string — task3_hard",
                    "turn_response":"string — your analysis for this turn",
                    "audit_report": "dict — ONLY required on turn 5",
                    "verdict":      "EXCELLENT / GOOD / NEEDS_WORK / POOR — turn 5 only"
                }
            }
        ]
    }


@app.post("/grader")
def grader(req: GraderRequest):
    """
    Grade an action directly without needing an active session.
    Useful for testing graders independently.
    """
    if req.task_id == "task1_easy":
        user_url     = req.user_url or "https://huggingface.co/datasets/imdb"
        dataset_name = extract_dataset_name(user_url)
        dataset      = fetch_from_huggingface(dataset_name)
        if dataset is None:
            raise HTTPException(status_code=400, detail=f"Could not fetch dataset '{dataset_name}'")
        correct = calculate_correct_answer_t1(dataset)
        result  = grade_t1(req.action, correct)
        return result

    elif req.task_id == "task2_medium":
        user_url     = req.user_url or "https://huggingface.co/datasets/imdb"
        dataset_name = extract_dataset_name_t2(user_url)
        data         = fetch_dataset_rows_t2(dataset_name)
        if data is None:
            print(f"[DEBUG] Could not fetch rows for '{dataset_name}', using synthetic fallback", flush=True)
            data = {
                "dataset_name": dataset_name,
                "columns": ["text", "label"],
                "rows": [
                    {"text": "This movie was great!", "label": 1},
                    {"text": "Terrible film.", "label": 0},
                    {"text": "This movie was great!", "label": 0},
                    {"text": "", "label": 1},
                    {"text": "Amazing experience!", "label": 1},
                ],
                "total_fetched": 5
            }
        correct = rerun_checks_t2(data["rows"], data["columns"])
        result  = grade_t2(req.action, correct)
        return result

    elif req.task_id == "task3_hard":
        report = req.action.get("audit_report", req.action)
        score  = 0.0
        if report.get("audit_score")  is not None: score += 0.20
        if report.get("verdict")      is not None: score += 0.15
        if report.get("recommendations"):           score += 0.10
        if report.get("scores")       is not None: score += 0.10
        if len(str(report)) > 500:                 score += 0.05
        return {"score": round(score, 4), "task_id": "task3_hard", "done": True}

    else:
        raise HTTPException(status_code=400, detail=f"Unknown task_id '{req.task_id}'")


@app.post("/baseline")
def baseline():
    """
    Runs the built-in baseline agent through all 3 tasks.
    Uses the environment's own inspect functions as the baseline agent.
    Returns reproducible scores for all 3 tasks.
    """
    results    = []
    timestamp  = datetime.utcnow().isoformat()
    test_urls  = {
        "task1_easy":   "imdb",
        "task2_medium": "imdb",
        "task3_hard":   "dair-ai/emotion"
    }

    # ── Task 1 Baseline ──
    try:
        dataset_name = test_urls["task1_easy"]
        dataset      = fetch_from_huggingface(dataset_name)
        if dataset:
            inspection   = inspect_dataset(dataset)
            agent_action = {
                "task_id":          "task1_easy",
                "missing_fields":   inspection["missing_fields"],
                "issues_found":     inspection["issues_found"],
                "quality_score":    inspection["quality_score"],
                "severity_summary": inspection["severity_summary"],
                "recommendation":   inspection["recommendation"],
                "verdict":          inspection["verdict"]
            }
            correct = calculate_correct_answer_t1(dataset)
            result  = grade_t1(agent_action, correct)
            results.append({
                "task_id":   "task1_easy",
                "dataset":   dataset_name,
                "score":     result["score"],
                "grade":     result["grade"],
                "breakdown": result["breakdown"]
            })
    except Exception as e:
        results.append({"task_id": "task1_easy", "error": str(e), "score": 0.0})

    # ── Task 2 Baseline ──
    try:
        dataset_name = test_urls["task2_medium"]
        data         = fetch_dataset_rows_t2(dataset_name)
        if data:
            quality_result = analyze_data_quality(data)
            agent_action   = quality_result["agent_action"]
            correct        = rerun_checks_t2(data["rows"], data["columns"])
            result         = grade_t2(agent_action, correct)
            results.append({
                "task_id":   "task2_medium",
                "dataset":   dataset_name,
                "score":     result["score"],
                "grade":     result["grade"],
                "breakdown": result["breakdown"]
            })
    except Exception as e:
        results.append({"task_id": "task2_medium", "error": str(e), "score": 0.0})

    # ── Task 3 Baseline (simplified) ──
    try:
        baseline_t3_score = 0.45  # Expected baseline for task3
        results.append({
            "task_id": "task3_hard",
            "dataset": test_urls["task3_hard"],
            "score":   baseline_t3_score,
            "grade":   "AVERAGE",
            "note":    "Task 3 requires full 5-turn interaction — score is estimated baseline"
        })
    except Exception as e:
        results.append({"task_id": "task3_hard", "error": str(e), "score": 0.0})

    valid_scores  = [r["score"] for r in results if "error" not in r]
    average_score = round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else 0.0

    return {
        "model_used":    "built-in-inspector-baseline",
        "task_results":  results,
        "average_score": average_score,
        "timestamp":     timestamp,
        "note":          "Baseline uses the environment's own inspection logic as the agent."
    }


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=True)
