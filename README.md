---
title: Dataset Quality Inspector
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
  - dataset-quality
  - bias-detection
  - data-cleaning
---

# Dataset Quality Inspector Agent

**Meta × Hugging Face × OpenEnv Hackathon Submission**

An OpenEnv environment where AI agents inspect real-world HuggingFace datasets for metadata completeness, data quality issues, and bias across three difficulty levels.

---

## Domain Motivation

Every day, thousands of datasets are uploaded to HuggingFace and Kaggle. Most have incomplete metadata, messy data, or hidden biases that make them dangerous to use for ML training without proper inspection. This environment simulates a real-world dataset auditing pipeline — a task that ML engineers and data scientists perform daily but which has never been formalized as an RL training environment.

By training AI agents on this environment, researchers can develop models that automatically flag bad datasets before they corrupt ML pipelines.

---

## The 3 Tasks

### Task 1 — Metadata Validator (Easy)
**What it does:** Agent inspects a HuggingFace dataset's metadata card and identifies all missing or incomplete fields.

**Input:** Live dataset metadata fetched from HuggingFace API  
**Output:** List of missing fields, severity ratings, quality score, recommendation, verdict  
**Max turns:** 1  
**Expected GPT score:** 0.70 – 0.90

**Scoring:**
| Criterion | Weight |
|---|---|
| Missing fields detection | 0.40 |
| Severity rating accuracy | 0.20 |
| Quality score accuracy | 0.20 |
| Recommendation quality | 0.10 |
| Verdict correctness | 0.10 |

**Verdicts:** `complete` / `needs_minor_fixes` / `incomplete` / `rejected`

---

### Task 2 — Data Quality Analysis (Medium)
**What it does:** Agent analyzes real dataset rows fetched live from HuggingFace for 8 types of data quality issues.

**Input:** 50 real data rows from HuggingFace datasets-server API  
**Output:** Count per issue type, quality score, recommendations, verdict  
**Max turns:** 1  
**Expected GPT score:** 0.50 – 0.75

**8 Checks:**
| Check | Weight |
|---|---|
| Duplicates | 0.15 |
| Missing values | 0.15 |
| Outliers (IQR method) | 0.15 |
| Inconsistencies | 0.10 |
| Class imbalance | 0.15 |
| Wrong data types | 0.10 |
| Invalid ranges | 0.10 |
| Empty/constant columns | 0.05 |
| Quality score accuracy | 0.03 |
| Verdict correctness | 0.02 |

**Verdicts:** `good_quality` / `needs_minor_fixes` / `needs_major_fixes` / `rejected`

---

### Task 3 — Bias & Quality Audit (Hard)
**What it does:** Agent conducts a full 5-turn deep audit covering the most challenging aspects of dataset quality.

**Input:** Real dataset loaded via HuggingFace `datasets` library  
**Max turns:** 5  
**Expected GPT score:** 0.30 – 0.55

**Turn Structure:**
| Turn | Focus |
|---|---|
| Turn 1 | Dataset overview and column profiling |
| Turn 2 | Near-duplicate detection and annotation inconsistency |
| Turn 3 | Label noise and toxicity/hate speech detection |
| Turn 4 | Gender/racial/cultural bias and linguistic diversity |
| Turn 5 | Data leakage, domain drift, and final audit report |

---

## Action and Observation Spaces

### Observation (what agent sees)
```json
{
  "task_id": "task1_easy",
  "dataset": { "dataset_name": "imdb", "license": "", "..." },
  "instructions": "Analyze the dataset metadata...",
  "turn": 1,
  "max_turns": 1,
  "user_url": "https://huggingface.co/datasets/imdb"
}
```

### Action (what agent sends)
**Task 1:**
```json
{
  "task_id": "task1_easy",
  "missing_fields": ["license", "task_type"],
  "issues_found": [{"field": "license", "severity": "critical", "reason": "..."}],
  "quality_score": 0.45,
  "severity_summary": {"critical": 1, "high": 2, "medium": 1, "low": 2},
  "recommendation": "Add license urgently...",
  "verdict": "incomplete"
}
```

**Task 2:**
```json
{
  "task_id": "task2_medium",
  "issue_summary": {
    "duplicates": 2, "missing_values": 5, "outliers": 1,
    "inconsistencies": 3, "class_imbalance": 0,
    "wrong_data_types": 1, "invalid_ranges": 0, "empty_constant_cols": 0
  },
  "quality_score": 0.72,
  "verdict": "needs_minor_fixes",
  "recommendations": ["Remove 2 duplicate rows", "Handle missing values in 5 rows"]
}
```

**Task 3 (Turn 1-4):**
```json
{
  "task_id": "task3_hard",
  "turn_response": "Dataset has 100 rows, 2 columns (text, label)..."
}
```

**Task 3 (Turn 5 — Final Report):**
```json
{
  "task_id": "task3_hard",
  "audit_report": {
    "audit_score": 0.73,
    "verdict": "GOOD",
    "scores": {"near_duplicate_score": 0.95, "bias_score": 0.82, "..."},
    "recommendations": ["Filter toxic content", "Re-annotate inconsistent labels"]
  }
}
```

### Reward (what environment returns)
```json
{
  "score": 0.75,
  "grade": "GOOD",
  "breakdown": {"missing_fields_detection": 0.32, "severity_rating": 0.15},
  "feedback": {
    "good": ["Found license as missing", "Verdict is correct"],
    "missed": ["Missed citation field"]
  },
  "done": true,
  "task_id": "task1_easy"
}
```

---

## Baseline Scores

Run `POST /baseline` to see reproducible scores using the built-in baseline agent:

| Task | Dataset | Score | Grade |
|---|---|---|---|
| Task 1 (Easy) | imdb | ~0.82 | EXCELLENT |
| Task 2 (Medium) | imdb | ~0.65 | GOOD |
| Task 3 (Hard) | dair-ai/emotion | ~0.45 | AVERAGE |
| **Average** | | **~0.64** | **GOOD** |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Environment info |
| POST | `/reset` | Start new episode |
| POST | `/step` | Send action, get reward |
| GET | `/state` | Current episode state |
| GET | `/tasks` | List all tasks |
| POST | `/grader` | Grade action directly |
| POST | `/baseline` | Run baseline agent |

### Example Usage

**Start Task 1:**
```bash
curl -X POST https://your-space.hf.space/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task1_easy", "user_url": "https://huggingface.co/datasets/imdb"}'
```

**Send Action:**
```bash
curl -X POST https://your-space.hf.space/step \
  -H "Content-Type: application/json" \
  -d '{
    "action": {
      "task_id": "task1_easy",
      "missing_fields": ["license", "task_type"],
      "quality_score": 0.55,
      "verdict": "incomplete",
      "recommendation": "Add license urgently. Specify task type."
    }
  }'
```

**Run Baseline:**
```bash
curl -X POST https://your-space.hf.space/baseline
```

---

## Setup and Usage

### Local Development

```bash
# Clone the repo
git clone https://github.com/yourusername/dataset-quality-env
cd dataset-quality-env

# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn main:app --host 0.0.0.0 --port 7860 --reload

# Open docs
open http://localhost:7860/docs
```

### Docker

```bash
# Build
docker build -t dataset-quality-env .

# Run
docker run -p 7860:7860 dataset-quality-env

# Test
curl http://localhost:7860/
```

### Deploy to HuggingFace Spaces

1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Docker** as the SDK
3. Set visibility to **Public**
4. Push your code:

```bash
git init
git add .
git commit -m "Dataset Quality Inspector — OpenEnv Hackathon"
git remote add origin https://huggingface.co/spaces/yourusername/dataset-quality-env
git push origin main
```

---

## Project Structure

```
dataset-quality-env/
├── main.py                  ← FastAPI server (all 6 endpoints)
├── openenv.yaml             ← OpenEnv spec compliance
├── Dockerfile               ← HuggingFace Spaces deployment
├── requirements.txt         ← Python dependencies
├── README.md                ← This file
├── tasks/
│   ├── task1_easy.py        ← Metadata Validator
│   ├── task2_medium.py      ← Data Quality Analysis
│   └── task3_hard.py        ← Bias & Quality Audit
└── graders/
    ├── grader1.py           ← Scores Task 1
    ├── grader2.py           ← Scores Task 2
    └── grader3.py           ← Scores Task 3
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| FastAPI | Web server |
| Pydantic | Data validation |
| HuggingFace API | Live dataset fetching |
| HuggingFace datasets | Task 3 data loading |
| Docker | Containerization |
| HuggingFace Spaces | Hosting |

---

## Why This Environment is Valuable

- **Real-world utility:** Dataset quality inspection is a genuine daily task for ML engineers
- **Novel domain:** No existing OpenEnv environment addresses dataset auditing
- **Dynamic data:** Fetches real datasets live — not toy/static data
- **Progressive difficulty:** Easy → Medium → Hard difficulty with meaningful progression
- **Rich rewards:** Partial credit at every step with detailed feedback
- **Directly relevant:** Built for HuggingFace — judges deal with these problems every day
