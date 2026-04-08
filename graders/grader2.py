"""
grader2.py
==========
Grader for Task 2 — Data Quality Analyzer
OpenEnv Project | Meta × Hugging Face Hackathon

What it does:
  Re-fetches the same dataset rows and reruns all 8 checks
  to compute ground truth, then scores your task2 output.

Scoring breakdown:
  Duplicates              → 0.15
  Missing values          → 0.15
  Outliers                → 0.15
  Inconsistencies         → 0.10
  Class imbalance         → 0.15
  Wrong data types        → 0.10
  Invalid ranges          → 0.10
  Empty/constant cols     → 0.05
  Quality score accuracy  → 0.03
  Verdict correctness     → 0.02
  Total                   → 1.00

Usage:
  python grader2.py
  → Enter dataset name
  → Paste your task2 JSON output
  → Type END when done
  → Get your score!

Requirements:
  pip install requests
"""
# ============================================
# grader2.py
# Grader for Task 2: Data Quality Analysis
# Scores agent response from 0.0 to 1.0
# Compatible with Google Colab
# ============================================

import json
import requests
from collections import Counter

WEIGHTS = {
    "duplicates":          0.15,
    "missing_values":      0.15,
    "outliers":            0.15,
    "inconsistencies":     0.10,
    "class_imbalance":     0.15,
    "wrong_data_types":    0.10,
    "invalid_ranges":      0.10,
    "empty_constant_cols": 0.05,
    "quality_score":       0.03,
    "verdict":             0.02,
}

def fetch_rows(dataset_name, limit=50):
    configs = [
        f"https://datasets-server.huggingface.co/rows?dataset={dataset_name}&config=default&split=train&offset=0&limit={limit}",
        f"https://datasets-server.huggingface.co/rows?dataset={dataset_name}&split=train&offset=0&limit={limit}",
        f"https://datasets-server.huggingface.co/rows?dataset={dataset_name}&config=plain_text&split=train&offset=0&limit={limit}",
    ]
    for url in configs:
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                raw      = r.json()
                rows_raw = raw.get("rows", [])
                if rows_raw:
                    rows    = [item.get("row", {}) for item in rows_raw]
                    columns = [f["name"] for f in raw["features"]] if raw.get("features") else list(rows[0].keys()) if rows else []
                    return rows, columns
        except:
            continue
    return None, None

def rerun_checks_t2(rows, columns):
    seen = {}
    correct_dup = 0
    for i, row in enumerate(rows):
        key = json.dumps(row, sort_keys=True)
        if key in seen: correct_dup += 1
        else: seen[key] = i

    correct_miss = 0
    for row in rows:
        for col in columns:
            val = row.get(col)
            if val is None or val == "" or str(val).lower() in ["null","nan"]:
                correct_miss += 1; break

    correct_out = 0
    for col in columns:
        values = []
        for row in rows:
            val = row.get(col)
            if val is not None and val != "":
                try: values.append(float(val))
                except: pass
        if len(values) < 5: continue
        sorted_ = sorted(values)
        q1 = sorted_[len(sorted_)//4]; q3 = sorted_[(len(sorted_)*3)//4]
        iqr = q3 - q1
        if iqr == 0: continue
        lower = q1 - 1.5*iqr; upper = q3 + 1.5*iqr
        for val in values:
            if val < lower or val > upper: correct_out += 1

    correct_incon = 0
    for col in columns:
        norm_map = {}
        for row in rows:
            val = row.get(col)
            if val is not None and isinstance(val, str) and val.strip() != "":
                norm = val.lower().strip().replace(".","").replace("-","").replace("_","")
                if norm not in norm_map: norm_map[norm] = set()
                norm_map[norm].add(val)
        for norm, variants in norm_map.items():
            if len(variants) > 1: correct_incon += 1; break

    correct_imbal = 0
    label_kws = ["label","target","class","category","sentiment","output","y","tag","type"]
    for col in columns:
        if not any(kw in col.lower() for kw in label_kws): continue
        values = [str(row.get(col)) for row in rows if row.get(col) is not None and row.get(col) != ""]
        if len(values) < 5: continue
        counts = Counter(values); total = sum(counts.values())
        if max(counts.values()) / total > 0.80: correct_imbal += 1

    correct_types = 0
    for col in columns:
        tc = {"int":0,"float":0,"str":0,"bool":0}
        for row in rows:
            val = row.get(col)
            if val is None or val == "": continue
            if isinstance(val, bool):    tc["bool"]  += 1
            elif isinstance(val, int):   tc["int"]   += 1
            elif isinstance(val, float): tc["float"] += 1
            elif isinstance(val, str):   tc["str"]   += 1
        active = {k for k,v in tc.items() if v > 0}
        if "int" in active and "float" in active: active.discard("int")
        if len(active) > 1: correct_types += 1

    correct_ranges = 0
    range_rules = {"age":(0,120),"year":(1900,2100),"rating":(0,10),"score":(0,100),
                   "percentage":(0,100),"percent":(0,100),"price":(0,1e9),
                   "salary":(0,1e9),"count":(0,1e9),"rank":(1,1e6)}
    for col in columns:
        rule = next((b for kw,b in range_rules.items() if kw in col.lower()), None)
        if not rule: continue
        min_v, max_v = rule
        for row in rows:
            val = row.get(col)
            if val is None or val == "": continue
            try:
                num = float(val)
                if num < min_v or num > max_v: correct_ranges += 1
            except: pass

    correct_cols = 0
    for col in columns:
        values = [str(row.get(col)) for row in rows if row.get(col) is not None and row.get(col) != ""]
        if len(values) == 0: correct_cols += 1
        elif len(set(values)) == 1 and len(values) == len(rows): correct_cols += 1

    penalty = (correct_dup*0.05 + correct_miss*0.02 + correct_out*0.03 +
               correct_incon*0.02 + correct_imbal*0.08 + correct_types*0.04 +
               correct_ranges*0.04 + correct_cols*0.05)
    correct_quality = round(max(0.0, min(1.0, 1.0 - penalty)), 2)

    hi = correct_dup + correct_out + correct_imbal + correct_ranges + correct_cols
    total = correct_dup+correct_miss+correct_out+correct_incon+correct_imbal+correct_types+correct_ranges+correct_cols

    if   correct_quality < 0.30 or hi >= 5:    verdict = "rejected"
    elif correct_quality < 0.55 or hi >= 3:    verdict = "needs_major_fixes"
    elif correct_quality < 0.80 or total > 2:  verdict = "needs_minor_fixes"
    else:                                       verdict = "good_quality"

    return {"duplicates":correct_dup,"missing_values":correct_miss,"outliers":correct_out,
            "inconsistencies":correct_incon,"class_imbalance":correct_imbal,
            "wrong_data_types":correct_types,"invalid_ranges":correct_ranges,
            "empty_constant_cols":correct_cols,"quality_score":correct_quality,
            "verdict":verdict,"total_issues":total}

def grade_t2(agent_action, correct):
    total_score = 0.0
    feedback_good = []; feedback_missed = []
    breakdown = {k: 0.0 for k in WEIGHTS}
    agent_summary = agent_action.get("issue_summary", {})

    check_labels = {
        "duplicates":"Duplicates","missing_values":"Missing Values",
        "outliers":"Outliers","inconsistencies":"Inconsistencies",
        "class_imbalance":"Class Imbalance","wrong_data_types":"Wrong Data Types",
        "invalid_ranges":"Invalid Ranges","empty_constant_cols":"Empty/Constant Columns",
    }

    for key, label in check_labels.items():
        agent_c   = agent_summary.get(key, 0)
        correct_c = correct[key]
        weight    = WEIGHTS[key]

        if correct_c == 0:
            if agent_c == 0:
                part = weight; feedback_good.append(f"{label}: Correctly found none (0)")
            else:
                part = max(0.0, weight - agent_c*0.01)
                feedback_missed.append(f"{label}: Reported {agent_c} but correct is 0 (false positives)")
        else:
            if agent_c == correct_c:
                part = weight; feedback_good.append(f"{label}: Exactly correct — found {agent_c}")
            elif agent_c == 0:
                part = 0.0; feedback_missed.append(f"{label}: Missed completely — correct is {correct_c}")
            else:
                ratio = min(agent_c, correct_c) / max(agent_c, correct_c)
                part  = round(ratio * weight, 4)
                if agent_c < correct_c:
                    feedback_missed.append(f"{label}: Found {agent_c} but {correct_c} exist — missed some")
                else:
                    feedback_missed.append(f"{label}: Found {agent_c} but only {correct_c} exist — over-reported")

        total_score += round(part, 4); breakdown[key] = round(part, 4)

    agent_qs = float(agent_action.get("quality_score", 0))
    diff     = abs(agent_qs - correct["quality_score"])
    if   diff <= 0.05: qs = WEIGHTS["quality_score"];               feedback_good.append(f"Quality score {agent_qs} is accurate (correct: {correct['quality_score']})")
    elif diff <= 0.15: qs = round(WEIGHTS["quality_score"]*0.7,4); feedback_missed.append(f"Quality score {agent_qs} is close but off (correct: {correct['quality_score']})")
    elif diff <= 0.25: qs = round(WEIGHTS["quality_score"]*0.3,4); feedback_missed.append(f"Quality score {agent_qs} is far off (correct: {correct['quality_score']})")
    else:              qs = 0.0;                                    feedback_missed.append(f"Quality score {agent_qs} is very wrong (correct: {correct['quality_score']})")
    total_score += qs; breakdown["quality_score"] = qs

    av = agent_action.get("verdict","").lower().strip()
    cv = correct["verdict"].lower().strip()
    vo = ["good_quality","needs_minor_fixes","needs_major_fixes","rejected"]
    if av == cv:
        vs = WEIGHTS["verdict"]; feedback_good.append(f"Verdict '{av}' is correct")
    elif av in vo:
        dist = abs(vo.index(av) - vo.index(cv))
        vs   = round(WEIGHTS["verdict"]*0.5,4) if dist==1 else 0.0
        feedback_missed.append(f"Verdict '{av}' wrong — correct is '{cv}'")
    else:
        vs = 0.0; feedback_missed.append(f"Invalid verdict. Use: {vo}")
    total_score += vs; breakdown["verdict"] = vs

    final = round(min(1.0, total_score), 4)
    if   final >= 0.85: gl, cm = "EXCELLENT", "Agent performed very well!"
    elif final >= 0.65: gl, cm = "GOOD",      "Good job but missed some issues."
    elif final >= 0.45: gl, cm = "AVERAGE",   "Found main issues but needs improvement."
    elif final >= 0.25: gl, cm = "POOR",      "Missed many issues."
    else:               gl, cm = "VERY POOR", "Needs significant improvement."

    return {"score":final,"grade":gl,"comment":cm,"breakdown":breakdown,
            "feedback":{"good":feedback_good,"missed":feedback_missed},"done":True,"task_id":"task2_medium"}

if __name__ == "__main__":



    # ─────────────────────────────────────────────
    # USER INPUT PLACEHOLDER
    # ─────────────────────────────────────────────

    print("=" * 60)
    print("GRADER 2 - Data Quality Analysis Scorer")
    print("=" * 60)
    print()
    print("INSTRUCTIONS:")
    print("  Step 1 -> Enter the dataset name")
    print("  Step 2 -> Paste your task2 JSON output")
    print("  Step 3 -> Type END and press Enter")
    print("  Step 4 -> See your score!")
    print()

    # ── STEP 1: Dataset name ──
    print("-" * 60)
    print("STEP 1: Enter the dataset name from your task2 run")
    print("Examples:")
    print("  FINAL-Bench/World-Model")
    print("  imdb")
    print("  ag_news")
    print("-" * 60)

    dataset_name = input("\nDataset name: ").strip()

    print(f"\nFetching rows from '{dataset_name}'...")
    rows, columns = fetch_rows(dataset_name)

    if rows is None:
        print("ERROR: Could not fetch rows. Check dataset name and try again.")
    else:
        print(f"Fetched {len(rows)} rows, {len(columns)} columns")
        correct = rerun_checks_t2(rows, columns)

        print("\nGROUND TRUTH (what correct answer looks like):")
        for k, v in correct.items():
            if k != "total_issues":
                print(f"  {k:<25} : {v}")

        # ── STEP 2: Paste task2 JSON output ──
        print()
        print("-" * 60)
        print("STEP 2: Paste your task2 JSON output below")
        print("(Copy the 'COPY BELOW INTO grader2.py' section from task2)")
        print()
        print("When finished pasting, type END on a new line and press Enter")
        print("-" * 60)
        print()

        lines = []
        while True:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)

        raw_input = "\n".join(lines).strip()

        try:
            agent_action = json.loads(raw_input)
            print("\nJSON parsed successfully!")
        except json.JSONDecodeError as e:
            print(f"\nERROR: Invalid JSON — {e}")
            print("Make sure you copied the complete JSON block.")
            agent_action = None

        if agent_action:
            result = grade_t2(agent_action, correct)

            print("\n" + "=" * 60)
            print("GRADING RESULTS")
            print("=" * 60)
            print(f"\nFINAL SCORE : {result['score']} / 1.0")
            print(f"GRADE       : {result['grade']}")
            print(f"COMMENT     : {result['comment']}")

            print("\nSCORE BREAKDOWN:")
            print(f"  {'Check':<30} {'Score':>10} {'Max':>8}")
            print(f"  {'-'*50}")
            for key, val in result['breakdown'].items():
                bar = "#" * int(val * 40)
                print(f"  {key:<30} {val:>10.4f} {WEIGHTS.get(key,0):>8.2f}  [{bar}]")
            print(f"  {'TOTAL':<30} {result['score']:>10.4f} {'1.00':>8}")

            print("\nWHAT YOU DID WELL:")
            if result['feedback']['good']:
                for item in result['feedback']['good']: print(f"  + {item}")
            else:
                print("  (nothing yet)")

            print("\nWHAT YOU MISSED:")
            if result['feedback']['missed']:
                for item in result['feedback']['missed']: print(f"  - {item}")
            else:
                print("  (nothing — perfect!)")

            print("\n" + "=" * 60)
            print("RESULT IN JSON FORMAT:")
            print(json.dumps({
                "score":     result['score'],
                "grade":     result['grade'],
                "breakdown": result['breakdown'],
                "feedback":  result['feedback']
            }, indent=2))
            print("=" * 60)
