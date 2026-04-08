"""
grader1.py
==========
Grader for Task 1 — Dataset Metadata Validator
OpenEnv Project | Meta × Hugging Face Hackathon

What it does:
  Scores the task1_easy.py output against the correct answer.
  Re-fetches the same dataset to compute ground truth,
  then compares your output field-by-field.

Scoring breakdown:
  Missing fields detection  → 0.40
  Severity rating accuracy  → 0.20
  Quality score accuracy    → 0.20
  Recommendation quality    → 0.10
  Verdict correctness       → 0.10
  Total                     → 1.00

Usage:
  python grader1.py
  → Paste the dataset_info JSON from task1 output
  → Then paste your agent_action JSON
  → Get your score!

Requirements:
  pip install requests
"""







import json

def grade_t1(agent_action, correct_answer):
    total_score     = 0.0
    feedback_good   = []
    feedback_missed = []
    breakdown = {
        "missing_fields_detection": 0.0,
        "severity_rating":          0.0,
        "quality_score_accuracy":   0.0,
        "recommendation_quality":   0.0,
        "verdict_correct":          0.0
    }

    agent_missing          = agent_action.get("missing_fields", [])
    agent_missing_lower    = [f.lower().strip() for f in agent_missing]
    correct_missing        = correct_answer.get("missing_fields", [])
    correct_missing_lower  = [f.lower().strip() for f in correct_missing]
    correct_critical_lower = [f.lower() for f in correct_answer.get("critical_fields", [])]

    correctly_found = [f for f in correct_missing_lower if f in agent_missing_lower]
    agent_missed    = [f for f in correct_missing_lower if f not in agent_missing_lower]
    false_positives = [f for f in agent_missing_lower if f not in correct_missing_lower]

    if len(correct_missing_lower) > 0:
        detection_score = len(correctly_found) / len(correct_missing_lower)
        critical_found  = [f for f in correct_critical_lower if f in agent_missing_lower]
        if len(correct_critical_lower) > 0:
            critical_ratio  = len(critical_found) / len(correct_critical_lower)
            detection_score = (detection_score * 0.6) + (critical_ratio * 0.4)
        if false_positives:
            detection_score = max(0.0, detection_score - len(false_positives) * 0.05)
        part1_score = round(detection_score * 0.40, 4)
    else:
        part1_score = 0.40 if not agent_missing_lower else 0.0

    total_score += part1_score
    breakdown["missing_fields_detection"] = part1_score
    if correctly_found:
        feedback_good.append(f"Found {len(correctly_found)}/{len(correct_missing_lower)} missing fields: {correctly_found}")
    if agent_missed:
        feedback_missed.append(f"Missed these fields: {agent_missed}")
    if false_positives:
        feedback_missed.append(f"Wrongly flagged as missing: {false_positives}")

    issues_found       = agent_action.get("issues_found", [])
    correct_high_lower = [f.lower() for f in correct_answer.get("high_fields", [])]
    severity_correct   = 0
    severity_total     = 0

    for issue in issues_found:
        field    = issue.get("field", "").lower().strip()
        severity = issue.get("severity", "").lower().strip()
        if field in correct_critical_lower:
            severity_total += 1
            if severity == "critical":               severity_correct += 1
            elif severity == "high":                 severity_correct += 0.5
        elif field in correct_high_lower:
            severity_total += 1
            if severity == "high":                   severity_correct += 1
            elif severity in ["critical", "medium"]: severity_correct += 0.5

    part2_score = round((severity_correct / severity_total) * 0.20, 4) if severity_total > 0 else 0.0
    total_score += part2_score
    breakdown["severity_rating"] = part2_score
    if severity_total > 0:
        if severity_correct == severity_total:
            feedback_good.append("All severity ratings correct")
        else:
            feedback_missed.append(f"Severity: {severity_correct}/{severity_total} correct")

    agent_quality_score = agent_action.get("quality_score", None)
    score_min           = correct_answer.get("correct_score_min", 0.0)
    score_max           = correct_answer.get("correct_score_max", 1.0)

    if agent_quality_score is not None:
        try:
            agent_score_float = float(agent_quality_score)
            if score_min <= agent_score_float <= score_max:
                part3_score = 0.20
                feedback_good.append(f"Quality score {agent_score_float} is accurate (range: {score_min}-{score_max})")
            else:
                distance    = score_min - agent_score_float if agent_score_float < score_min else agent_score_float - score_max
                part3_score = 0.15 if distance <= 0.10 else 0.10 if distance <= 0.20 else 0.05 if distance <= 0.30 else 0.0
                feedback_missed.append(f"Quality score {agent_score_float} outside range ({score_min}-{score_max})")
        except:
            part3_score = 0.0
            feedback_missed.append("Quality score must be a number")
    else:
        part3_score = 0.0
        feedback_missed.append("No quality score provided")

    total_score += part3_score
    breakdown["quality_score_accuracy"] = part3_score

    recommendation          = agent_action.get("recommendation", "")
    correct_critical_fields = correct_answer.get("critical_fields", [])
    correct_high_fields     = correct_answer.get("high_fields", [])
    part4_score             = 0.0

    if recommendation and len(recommendation) > 20:
        rec_lower          = recommendation.lower()
        critical_mentioned = sum(1 for f in correct_critical_fields if f.lower() in rec_lower)
        high_mentioned     = sum(1 for f in correct_high_fields     if f.lower() in rec_lower)
        total_important    = len(correct_critical_fields) + len(correct_high_fields)
        if total_important > 0:
            ratio       = (critical_mentioned + high_mentioned) / total_important
            part4_score = round(ratio * 0.10, 4)
            if ratio >= 0.5:
                feedback_good.append("Recommendation mentions key missing fields")
            else:
                feedback_missed.append("Recommendation should mention critical/high fields")
        else:
            part4_score = 0.10
            feedback_good.append("Recommendation provided")
    else:
        feedback_missed.append("Recommendation too short or missing")

    total_score += part4_score
    breakdown["recommendation_quality"] = part4_score

    agent_verdict   = agent_action.get("verdict", "").lower().strip()
    correct_verdict = correct_answer.get("correct_verdict", "").lower().strip()
    verdict_order   = ["complete", "needs_minor_fixes", "incomplete", "rejected"]

    if agent_verdict == correct_verdict:
        part5_score = 0.10
        feedback_good.append(f"Verdict '{agent_verdict}' is correct")
    elif agent_verdict in verdict_order:
        try:
            distance    = abs(verdict_order.index(agent_verdict) - verdict_order.index(correct_verdict))
            part5_score = 0.05 if distance == 1 else 0.0
            feedback_missed.append(f"Verdict '{agent_verdict}' wrong. Correct: '{correct_verdict}'")
        except:
            part5_score = 0.0
    else:
        part5_score = 0.0
        feedback_missed.append(f"Invalid verdict. Use: {verdict_order}")

    total_score += part5_score
    breakdown["verdict_correct"] = part5_score

    return {
        "score":     round(min(1.0, total_score), 4),
        "breakdown": breakdown,
        "feedback":  {"good": feedback_good, "missed": feedback_missed},
        "done":      True,
        "task_id":   "task1_easy"
    }


def calculate_correct_answer_t1(dataset):
    missing_fields  = []
    critical_fields = []
    high_fields     = []
    medium_fields   = []
    low_fields      = []

    if not dataset.get("license")             or dataset["license"] == "":
        missing_fields.append("license");            critical_fields.append("license")
    if not dataset.get("description")         or dataset["description"] == "":
        missing_fields.append("description");        critical_fields.append("description")
    if not dataset.get("source")              or dataset["source"] == "":
        missing_fields.append("source");             critical_fields.append("source")
    if not dataset.get("task_type")           or dataset["task_type"] == "":
        missing_fields.append("task_type");          high_fields.append("task_type")
    if not dataset.get("column_descriptions") or dataset["column_descriptions"] == {}:
        missing_fields.append("column_descriptions"); high_fields.append("column_descriptions")
    if not dataset.get("author")              or dataset["author"] == "":
        missing_fields.append("author");             high_fields.append("author")
    if not dataset.get("language")            or dataset["language"] == "":
        missing_fields.append("language");           medium_fields.append("language")
    if not dataset.get("date_created")        or dataset["date_created"] == "":
        missing_fields.append("date_created");       medium_fields.append("date_created")
    if not dataset.get("num_rows")            or dataset["num_rows"] == 0:
        missing_fields.append("num_rows");           medium_fields.append("num_rows")
    if not dataset.get("tags")               or dataset["tags"] == []:
        missing_fields.append("tags");               low_fields.append("tags")
    if not dataset.get("citation")           or dataset["citation"] == "":
        missing_fields.append("citation");           low_fields.append("citation")

    if len(critical_fields) >= 2:                              verdict = "rejected"
    elif len(critical_fields) == 1 or len(high_fields) >= 2:  verdict = "incomplete"
    elif missing_fields:                                        verdict = "needs_minor_fixes"
    else:                                                       verdict = "complete"

    total_fields  = 12
    filled_fields = total_fields - len(missing_fields)
    score         = max(0.0, (filled_fields / total_fields) - len(critical_fields) * 0.15)

    return {
        "missing_fields":    missing_fields,
        "critical_fields":   critical_fields,
        "high_fields":       high_fields,
        "medium_fields":     medium_fields,
        "low_fields":        low_fields,
        "correct_verdict":   verdict,
        "correct_score_min": round(max(0.0, score - 0.15), 2),
        "correct_score_max": round(min(1.0, score + 0.15), 2)
    }

if __name__ == "__main__":



    # =====================================================
    # PASTE YOUR TASK1 JSON OUTPUT HERE
    # =====================================================

    print("=" * 60)
    print("GRADER 1 - Paste your Task1 JSON output below")
    print("=" * 60)
    print()
    print("Paste the JSON you got from task1_easy.py")
    print("It looks like this:")
    print("""
    {
      "dataset_name": "imdb",
      "source": "Hugging Face",
      "license": "",
      ...
    }
    """)
    print("After pasting, press Enter twice to finish.")
    print("-" * 60)

    # Collect multi-line JSON input
    lines = []
    while True:
        line = input()
        if line == "":
            if lines:
                break
        else:
            lines.append(line)

    task1_json = "\n".join(lines)

    # Parse it
    try:
        dataset = json.loads(task1_json)
        print(f"\nDataset loaded: {dataset.get('dataset_name')}")
    except json.JSONDecodeError as e:
        print(f"\nERROR parsing JSON: {e}")
        print("Make sure you copied the complete JSON from task1")
        exit()

    # Calculate correct answer
    correct_answer = calculate_correct_answer_t1(dataset)

    print("\nCorrect answer calculated automatically:")
    print(f"  Missing fields : {correct_answer['missing_fields']}")
    print(f"  Verdict        : {correct_answer['correct_verdict']}")
    print(f"  Score range    : {correct_answer['correct_score_min']} to {correct_answer['correct_score_max']}")

    # Now ask for their inspection result
    print()
    print("-" * 60)
    print("Now paste YOUR INSPECTION of this dataset.")
    print("What did YOU find missing? Rate severity. Give verdict.")
    print()
    print("Format:")
    print("""
    {
      "task_id": "task1_easy",
      "missing_fields": ["license", "task_type"],
      "issues_found": [
        {
          "field": "license",
          "issue": "License is missing",
          "severity": "critical",
          "reason": "Cannot use dataset without license"
        }
      ],
      "quality_score": 0.55,
      "severity_summary": {"critical": 1, "high": 0, "medium": 0, "low": 0},
      "recommendation": "Add license urgently",
      "verdict": "incomplete"
    }
    """)
    print("After pasting, press Enter twice to finish.")
    print("-" * 60)

    lines2 = []
    while True:
        line = input()
        if line == "":
            if lines2:
                break
        else:
            lines2.append(line)

    your_answer_json = "\n".join(lines2)

    try:
        your_answer = json.loads(your_answer_json)
        print(f"\nYour answer loaded successfully!")
    except json.JSONDecodeError as e:
        print(f"\nERROR parsing your answer JSON: {e}")
        exit()

    # Grade it
    result = grade_t1(your_answer, correct_answer)

    # Print results
    print()
    print("=" * 60)
    print("GRADING RESULTS")
    print("=" * 60)
    print(f"FINAL SCORE : {result['score']} / 1.0")
    print()
    print("BREAKDOWN:")
    for key, value in result['breakdown'].items():
        bar = "#" * int(value * 50)
        print(f"  {key:35} : {value:.4f}  [{bar}]")

    print()
    print("WHAT YOU DID WELL:")
    if result['feedback']['good']:
        for item in result['feedback']['good']:
            print(f"  + {item}")
    else:
        print("  (nothing yet)")

    print()
    print("WHAT YOU MISSED:")
    if result['feedback']['missed']:
        for item in result['feedback']['missed']:
            print(f"  - {item}")
    else:
        print("  (nothing - perfect!)")

    score = result['score']
    if   score >= 0.85: grade_label, comment = "EXCELLENT", "Great job!"
    elif score >= 0.65: grade_label, comment = "GOOD",      "Well done but missed some things."
    elif score >= 0.45: grade_label, comment = "AVERAGE",   "Found main issues but needs improvement."
    elif score >= 0.25: grade_label, comment = "POOR",      "Missed many important issues."
    else:               grade_label, comment = "VERY POOR", "Needs significant improvement."

    print()
    print(f"GRADE   : {grade_label}")
    print(f"COMMENT : {comment}")
    print("=" * 60)

