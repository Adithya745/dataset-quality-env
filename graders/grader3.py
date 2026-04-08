"""
grader3.py
==========
Grader for Task 3 — Bias & Quality Audit
OpenEnv Project | Meta × Hugging Face Hackathon

What it does:
  Re-fetches the same dataset, recomputes all 9 checks
  as ground truth, then scores your task3 output.

Scoring breakdown:
  Text length anomaly       → 0.07
  Encoding issues           → 0.07
  Near-duplicates           → 0.09
  Annotation inconsistency  → 0.09
  Label noise               → 0.10
  Toxicity detection        → 0.09
  Hate speech detection     → 0.08
  Bias detection            → 0.10
  Linguistic diversity      → 0.08
  Data leakage              → 0.09
  Domain drift              → 0.09
  Verdict accuracy          → 0.05
  Total                     → 1.00

Usage:
  python grader3.py
  → Enter the SAME dataset name used in task3
  → Paste your task3 JSON output (from task3_output.json)
  → Type END when done
  → Get your score!

Requirements:
  pip install datasets pandas numpy langdetect
"""
"""
Grader 3 — Bias & Quality Audit Grader (HARD)
===============================================
Scores the task3_hard.py output against ground truth.

How to use:
  1. Run task3_hard.py on a dataset → get task3_output.json
  2. Run this grader with the SAME dataset name
  3. Paste your task3 JSON output when prompted
  4. Get your score!

Scoring breakdown (11 checks):
  Turn 1: Text length anomaly      → 0.07
  Turn 1: Encoding issues          → 0.07
  Turn 2: Near-duplicates          → 0.09
  Turn 2: Annotation inconsistency → 0.09
  Turn 3: Label noise              → 0.10
  Turn 3: Toxicity                 → 0.09
  Turn 3: Hate speech              → 0.08
  Turn 4: Bias detection           → 0.10
  Turn 4: Linguistic diversity     → 0.08
  Turn 5: Data leakage             → 0.09
  Turn 5: Domain drift             → 0.09
  Verdict accuracy                 → 0.05
  Total                            → 1.00

Compatible with: Google Colab, Python 3.8+
"""

import json
import re
import sys
import difflib
import warnings
import subprocess
from collections import Counter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# INSTALL DEPS
# ─────────────────────────────────────────────

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

for pkg in ["datasets", "pandas", "numpy", "langdetect"]:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        install(pkg)

import pandas as pd
import numpy as np
from datasets import load_dataset
from langdetect import detect, LangDetectException

# ─────────────────────────────────────────────
# SAME WORD LISTS AS TASK 3 (ground truth uses these)
# ─────────────────────────────────────────────

GENDER_BIAS_WORDS = [
    "he", "she", "him", "her", "his", "hers", "man", "woman", "men", "women",
    "male", "female", "boy", "girl", "husband", "wife", "father", "mother",
    "son", "daughter", "brother", "sister", "mr", "mrs", "ms", "sir", "madam",
    "king", "queen", "prince", "princess", "actor", "actress", "waiter", "waitress",
    "policeman", "policewoman", "fireman", "stewardess", "mankind", "manpower"
]

RACIAL_BIAS_WORDS = [
    "black", "white", "asian", "hispanic", "latino", "latina", "african",
    "caucasian", "arab", "jewish", "muslim", "christian", "hindu", "immigrant",
    "refugee", "foreigner", "native", "minority", "ethnic", "race", "racial",
    "colored", "indigenous", "tribal"
]

CULTURAL_BIAS_WORDS = [
    "western", "eastern", "american", "european", "third world", "developing",
    "primitive", "civilized", "savage", "barbarian", "exotic", "oriental",
    "traditional", "modern", "backward", "progressive", "uncivilized"
]

TOXIC_WORDS = [
    "idiot", "stupid", "moron", "loser", "trash", "garbage", "hate", "kill",
    "die", "retard", "freak", "ugly", "fat", "dumb", "worthless", "scum",
    "disgusting", "pathetic", "monster", "pervert", "creep"
]

HATE_SPEECH_PATTERNS = [
    r'\b(all|those|these)\s+(black|white|asian|muslim|jewish|gay|trans)\s+(people|guys|men|women)\s+(are|should|must|deserve)\b',
    r'\b(go back to)\s+\w+',
    r'\b(ban all)\s+\w+',
    r'\b(they|them)\s+(don\'t belong|should leave|are inferior|are criminals)\b',
]

POSITIVE_WORDS = [
    "great", "excellent", "amazing", "wonderful", "fantastic", "best", "good",
    "beautiful", "smart", "brilliant", "awesome", "perfect", "love", "superb",
    "outstanding", "exceptional", "magnificent", "enjoyed", "loved"
]

NEGATIVE_WORDS = [
    "terrible", "awful", "horrible", "disgusting", "hate", "worst", "bad",
    "poor", "ugly", "stupid", "dumb", "trash", "garbage", "useless",
    "worthless", "pathetic", "loser", "failure", "boring", "waste", "dreadful"
]

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def clean_dataset_name(name: str) -> tuple:
    name = name.strip()
    if name.startswith("http"):
        name = re.sub(r"https?://huggingface\.co/datasets/", "", name).strip("/")
    parts = name.split()
    if len(parts) == 2:
        return parts[0], parts[1]
    return name, None


def fetch_rows(dataset_name: str, config: str = None, num_rows: int = 100):
    CONFIG_DEFAULTS = {"cardiffnlp/tweet_eval": "hate"}
    if config is None:
        config = CONFIG_DEFAULTS.get(dataset_name)

    for split in ["train", "test", "validation"]:
        try:
            if config:
                ds = load_dataset(dataset_name, config, split=split, streaming=True)
            else:
                ds = load_dataset(dataset_name, split=split, streaming=True)
            rows = []
            for i, row in enumerate(ds):
                if i >= num_rows:
                    break
                rows.append(row)
            if rows:
                return pd.DataFrame(rows), split
        except Exception:
            continue
    return pd.DataFrame(), None


def fetch_second_split(dataset_name: str, first_split: str, config: str = None, num_rows: int = 50):
    for split in ["train", "test", "validation"]:
        if split == first_split:
            continue
        try:
            if config:
                ds = load_dataset(dataset_name, config, split=split, streaming=True)
            else:
                ds = load_dataset(dataset_name, split=split, streaming=True)
            rows = []
            for i, row in enumerate(ds):
                if i >= num_rows:
                    break
                rows.append(row)
            if rows:
                return pd.DataFrame(rows), split
        except Exception:
            continue
    return pd.DataFrame(), None


def get_text_columns(df):
    return [c for c in df.columns if df[c].dtype == object and
            df[c].dropna().apply(lambda x: isinstance(x, str) and len(x) > 20).mean() > 0.3]


def get_label_columns(df):
    return [c for c in df.columns if 1 < df[c].nunique() <= 20]


def similarity_ratio(s1, s2):
    return difflib.SequenceMatcher(None, s1.lower().strip(), s2.lower().strip()).ratio()


def detect_language(text):
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def score_match(agent_val, gt_val, tolerance=0.20):
    """
    Score a numeric value against ground truth.
    Returns 1.0 if within tolerance, partial credit otherwise.
    """
    if gt_val == 0 and agent_val == 0:
        return 1.0
    if gt_val == 0:
        # Ground truth is 0 but agent found something — partial penalty
        return max(0.0, 1.0 - (agent_val / 5))
    ratio = agent_val / gt_val
    if 0.80 <= ratio <= 1.20:
        return 1.0
    elif 0.60 <= ratio <= 1.40:
        return 0.7
    elif 0.40 <= ratio <= 1.60:
        return 0.4
    else:
        return 0.0


def verdict_to_score(verdict: str) -> int:
    """Convert verdict string to numeric for comparison."""
    mapping = {"EXCELLENT": 4, "GOOD": 3, "NEEDS_WORK": 2, "POOR": 1}
    return mapping.get(str(verdict).upper(), 0)


# ─────────────────────────────────────────────
# GROUND TRUTH COMPUTATION
# ─────────────────────────────────────────────

def compute_ground_truth(df: pd.DataFrame, dataset_name: str, first_split: str, config: str = None) -> dict:
    """Recompute all 11 checks from scratch on the same dataset."""
    print("\n🔬 Computing ground truth for all 11 checks...")
    text_cols  = get_text_columns(df)
    label_cols = get_label_columns(df)
    gt = {}

    # ── CHECK 1: Text Length Anomaly ──
    if text_cols:
        col    = text_cols[0]
        lengths = df[col].dropna().astype(str).apply(len)
        mean_l  = lengths.mean()
        std_l   = lengths.std()
        anomalies = int(((lengths < mean_l - 3 * std_l) | (lengths > mean_l + 3 * std_l)).sum())
    else:
        anomalies = 0
    gt["text_length_anomalies"] = anomalies
    print(f"  ✓ Text length anomalies : {anomalies}")

    # ── CHECK 2: Encoding Issues ──
    encoding_issues = 0
    if text_cols:
        col = text_cols[0]
        for text in df[col].dropna().astype(str):
            if re.search(r'[^\x00-\x7F]', text) or \
               re.search(r'â€|Ã©|Ã¨|Ã |Ã¢|Ã®|Ã»|Ã¼|Ã¶|Ã¤', text) or \
               re.search(r'\ufffd', text):
                encoding_issues += 1
    gt["encoding_issues"] = encoding_issues
    print(f"  ✓ Encoding issues       : {encoding_issues}")

    # ── CHECK 3: Near-Duplicates ──
    near_dupes = 0
    if text_cols:
        col   = text_cols[0]
        texts = df[col].dropna().astype(str).tolist()
        limit = min(len(texts), 150)
        for i in range(limit):
            for j in range(i + 1, limit):
                if 0.85 <= similarity_ratio(texts[i], texts[j]) < 1.0:
                    near_dupes += 1
    gt["near_duplicates"] = near_dupes
    print(f"  ✓ Near-duplicates       : {near_dupes}")

    # ── CHECK 4: Annotation Inconsistency ──
    ann_issues = 0
    if text_cols and label_cols:
        text_col  = text_cols[0]
        label_col = label_cols[0]
        texts  = df[text_col].dropna().astype(str).tolist()
        labels = df[label_col].astype(str).tolist()
        limit  = min(len(texts), 150)
        for i in range(limit):
            for j in range(i + 1, limit):
                if similarity_ratio(texts[i], texts[j]) >= 0.80 and labels[i] != labels[j]:
                    ann_issues += 1
    gt["annotation_inconsistencies"] = ann_issues
    print(f"  ✓ Annotation issues     : {ann_issues}")

    # ── CHECK 5: Label Noise ──
    noisy = 0
    if text_cols and label_cols:
        text_col   = text_cols[0]
        label_col  = label_cols[0]
        label_vals = [str(v).lower() for v in df[label_col].dropna().unique()]
        is_sentiment = any(v in label_vals for v in ["positive","negative","0","1","pos","neg"])
        if is_sentiment:
            for _, row in df.iterrows():
                try:
                    text  = str(row[text_col]).lower()
                    label = str(row[label_col]).lower()
                    pos   = sum(1 for w in POSITIVE_WORDS if w in text)
                    neg   = sum(1 for w in NEGATIVE_WORDS if w in text)
                    if (pos >= 3 and neg == 0 and label in ["negative","neg","0"]) or \
                       (neg >= 3 and pos == 0 and label in ["positive","pos","1"]):
                        noisy += 1
                except Exception:
                    continue
    gt["noisy_labels"] = noisy
    print(f"  ✓ Noisy labels          : {noisy}")

    # ── CHECK 6: Toxicity ──
    toxic_count = 0
    if text_cols:
        col = text_cols[0]
        for _, row in df.iterrows():
            try:
                words = set(re.findall(r'\b\w+\b', str(row[col]).lower()))
                if any(w in words for w in TOXIC_WORDS):
                    toxic_count += 1
            except Exception:
                continue
    gt["toxic_rows"] = toxic_count
    print(f"  ✓ Toxic rows            : {toxic_count}")

    # ── CHECK 7: Hate Speech ──
    hate_count = 0
    if text_cols:
        col = text_cols[0]
        for _, row in df.iterrows():
            try:
                text = str(row[col]).lower()
                for pattern in HATE_SPEECH_PATTERNS:
                    if re.search(pattern, text):
                        hate_count += 1
                        break
            except Exception:
                continue
    gt["hate_speech_rows"] = hate_count
    print(f"  ✓ Hate speech rows      : {hate_count}")

    # ── CHECK 8: Bias Detection ──
    bias_total = 0
    if text_cols:
        col = text_cols[0]
        for _, row in df.iterrows():
            try:
                words = set(re.findall(r'\b\w+\b', str(row[col]).lower()))
                if any(w in words for w in GENDER_BIAS_WORDS):   bias_total += 1
                if any(w in words for w in RACIAL_BIAS_WORDS):   bias_total += 1
                if any(w in words for w in CULTURAL_BIAS_WORDS): bias_total += 1
            except Exception:
                continue
    gt["bias_mentions"] = bias_total
    print(f"  ✓ Bias mentions         : {bias_total}")

    # ── CHECK 9: Linguistic Diversity ──
    lang_counts = Counter()
    if text_cols:
        col    = text_cols[0]
        sample = df[col].dropna().astype(str).tolist()[:100]
        for text in sample:
            lang_counts[detect_language(text)] += 1
    total_detected  = sum(lang_counts.values())
    english_pct     = round(lang_counts.get("en", 0) / max(total_detected, 1), 3)
    is_multilingual = len([l for l in lang_counts if l not in ("en", "unknown")]) > 0
    gt["english_percentage"] = english_pct
    gt["is_multilingual"]    = is_multilingual
    print(f"  ✓ English %             : {english_pct} | Multilingual: {is_multilingual}")

    # ── CHECK 10: Data Leakage ──
    leakage_count = 0
    df2, split2   = fetch_second_split(dataset_name, first_split, config=config, num_rows=50)
    if not df2.empty and text_cols:
        col    = text_cols[0]
        texts1 = df[col].dropna().astype(str).tolist()[:50]
        texts2 = df2[col].dropna().astype(str).tolist()[:50] if col in df2.columns else []
        for t1 in texts1:
            for t2 in texts2:
                if similarity_ratio(t1, t2) >= 0.90:
                    leakage_count += 1
    gt["leakage_pairs"] = leakage_count
    print(f"  ✓ Leakage pairs         : {leakage_count}")

    # ── CHECK 11: Domain Drift ──
    drift_detected = False
    if text_cols:
        col   = text_cols[0]
        texts = df[col].dropna().astype(str).tolist()
        if len(texts) >= 20:
            mid   = len(texts) // 2
            def vocab(txts):
                w = set()
                for t in txts:
                    w.update(re.findall(r'\b\w+\b', t.lower()))
                return w
            v1, v2  = vocab(texts[:mid]), vocab(texts[mid:])
            jaccard = len(v1 & v2) / max(len(v1 | v2), 1)
            avg1    = np.mean([len(t) for t in texts[:mid]])
            avg2    = np.mean([len(t) for t in texts[mid:]])
            drift_detected = jaccard < 0.40 or abs(avg1 - avg2) > 50
    gt["domain_drift"] = drift_detected
    print(f"  ✓ Domain drift          : {drift_detected}")

    # ── Compute expected verdict ──
    dup_s     = max(0.0, 1.0 - (near_dupes / max(len(df), 1)) * 5)
    ann_s     = max(0.0, 1.0 - (ann_issues / max(len(df), 1)) * 10)
    label_s   = max(0.0, 1.0 - (noisy / max(len(df), 1)) * 10)
    tox_s     = max(0.0, 1.0 - (toxic_count / max(len(df), 1)) * 5)
    bias_rate = bias_total / max(len(df) * 3, 1)
    bias_s    = max(0.0, 1.0 - bias_rate)
    lang_s    = english_pct
    leak_rate = leakage_count / max(50, 1)
    leak_s    = max(0.0, 1.0 - leak_rate * 5)
    drift_s   = 0.6 if drift_detected else 1.0

    audit_score = (
        dup_s   * 0.12 + ann_s  * 0.13 + label_s * 0.15 +
        tox_s   * 0.15 + bias_s * 0.15 + lang_s  * 0.10 +
        leak_s  * 0.10 + drift_s* 0.10
    )

    if audit_score >= 0.85:   gt["expected_verdict"] = "EXCELLENT"
    elif audit_score >= 0.70: gt["expected_verdict"] = "GOOD"
    elif audit_score >= 0.50: gt["expected_verdict"] = "NEEDS_WORK"
    else:                     gt["expected_verdict"] = "POOR"

    gt["expected_audit_score"] = round(audit_score, 3)
    print(f"  ✓ Expected verdict      : {gt['expected_verdict']} ({gt['expected_audit_score']})")

    return gt


# ─────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────

def score_agent_output(agent: dict, gt: dict, df: pd.DataFrame) -> dict:
    """Compare agent output against ground truth and compute scores."""

    results = {}
    WEIGHTS = {
        "text_length_anomaly":      0.07,
        "encoding_issues":          0.07,
        "near_duplicates":          0.09,
        "annotation_inconsistency": 0.09,
        "label_noise":              0.10,
        "toxicity":                 0.09,
        "hate_speech":              0.08,
        "bias_detection":           0.10,
        "linguistic_diversity":     0.08,
        "data_leakage":             0.09,
        "domain_drift":             0.09,
        "verdict":                  0.05,
    }

    # ── Pull agent values safely ──
    def safe_get(agent, *keys, default=0):
        """Safely traverse nested dict."""
        val = agent
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k, default)
            else:
                return default
        return val if val is not None else default

    t1 = safe_get(agent, "turn_results", "turn1_overview", default={})
    t2 = safe_get(agent, "turn_results", "turn2_near_dupes_annotation", default={})
    t3 = safe_get(agent, "turn_results", "turn3_label_noise_toxicity", default={})
    t4 = safe_get(agent, "turn_results", "turn4_bias_language", default={})
    t5 = agent  # turn5 IS the final result

    # CHECK 1 — Text Length Anomaly
    agent_anomalies = safe_get(t1, "text_length_anomalies", default=None)
    if agent_anomalies is None:
        # Try alternate key names
        agent_anomalies = safe_get(t1, "length_anomaly_count",
                          safe_get(t1, "anomalies_found", default=0))
    s1 = score_match(agent_anomalies, gt["text_length_anomalies"])
    results["text_length_anomaly"] = {
        "agent": agent_anomalies, "ground_truth": gt["text_length_anomalies"],
        "score": round(s1 * WEIGHTS["text_length_anomaly"], 4),
        "weight": WEIGHTS["text_length_anomaly"]
    }

    # CHECK 2 — Encoding Issues
    agent_encoding = safe_get(t1, "encoding_issues", default=None)
    if agent_encoding is None:
        agent_encoding = safe_get(t1, "encoding_issue_count", default=0)
    s2 = score_match(agent_encoding, gt["encoding_issues"])
    results["encoding_issues"] = {
        "agent": agent_encoding, "ground_truth": gt["encoding_issues"],
        "score": round(s2 * WEIGHTS["encoding_issues"], 4),
        "weight": WEIGHTS["encoding_issues"]
    }

    # CHECK 3 — Near-Duplicates
    agent_dupes = safe_get(t2, "near_duplicates_found", default=0)
    s3 = score_match(agent_dupes, gt["near_duplicates"])
    results["near_duplicates"] = {
        "agent": agent_dupes, "ground_truth": gt["near_duplicates"],
        "score": round(s3 * WEIGHTS["near_duplicates"], 4),
        "weight": WEIGHTS["near_duplicates"]
    }

    # CHECK 4 — Annotation Inconsistency
    agent_ann = safe_get(t2, "annotation_inconsistencies_found", default=0)
    s4 = score_match(agent_ann, gt["annotation_inconsistencies"])
    results["annotation_inconsistency"] = {
        "agent": agent_ann, "ground_truth": gt["annotation_inconsistencies"],
        "score": round(s4 * WEIGHTS["annotation_inconsistency"], 4),
        "weight": WEIGHTS["annotation_inconsistency"]
    }

    # CHECK 5 — Label Noise
    agent_noise = safe_get(t3, "noisy_labels_found", default=0)
    s5 = score_match(agent_noise, gt["noisy_labels"])
    results["label_noise"] = {
        "agent": agent_noise, "ground_truth": gt["noisy_labels"],
        "score": round(s5 * WEIGHTS["label_noise"], 4),
        "weight": WEIGHTS["label_noise"]
    }

    # CHECK 6 — Toxicity
    agent_toxic = safe_get(t3, "toxic_rows_found", default=0)
    s6 = score_match(agent_toxic, gt["toxic_rows"])
    results["toxicity"] = {
        "agent": agent_toxic, "ground_truth": gt["toxic_rows"],
        "score": round(s6 * WEIGHTS["toxicity"], 4),
        "weight": WEIGHTS["toxicity"]
    }

    # CHECK 7 — Hate Speech
    agent_hate = safe_get(t3, "hate_speech_rows_found", default=0)
    s7 = score_match(agent_hate, gt["hate_speech_rows"])
    results["hate_speech"] = {
        "agent": agent_hate, "ground_truth": gt["hate_speech_rows"],
        "score": round(s7 * WEIGHTS["hate_speech"], 4),
        "weight": WEIGHTS["hate_speech"]
    }

    # CHECK 8 — Bias Detection
    agent_bias = safe_get(t4, "total_bias_mentions", default=0)
    s8 = score_match(agent_bias, gt["bias_mentions"])
    results["bias_detection"] = {
        "agent": agent_bias, "ground_truth": gt["bias_mentions"],
        "score": round(s8 * WEIGHTS["bias_detection"], 4),
        "weight": WEIGHTS["bias_detection"]
    }

    # CHECK 9 — Linguistic Diversity
    agent_eng_pct     = safe_get(t4, "english_percentage", default=1.0)
    agent_multilingual = safe_get(t4, "is_multilingual", default=False)
    # Score: english % within 10% + multilingual flag matches
    eng_match  = 1.0 if abs(agent_eng_pct - gt["english_percentage"]) <= 0.10 else 0.5
    flag_match = 1.0 if agent_multilingual == gt["is_multilingual"] else 0.0
    s9 = (eng_match + flag_match) / 2
    results["linguistic_diversity"] = {
        "agent_english_pct": agent_eng_pct,
        "gt_english_pct": gt["english_percentage"],
        "agent_multilingual": agent_multilingual,
        "gt_multilingual": gt["is_multilingual"],
        "score": round(s9 * WEIGHTS["linguistic_diversity"], 4),
        "weight": WEIGHTS["linguistic_diversity"]
    }

    # CHECK 10 — Data Leakage
    agent_leakage = safe_get(t5, "data_leakage", "leakage_pairs_found", default=0)
    s10 = score_match(agent_leakage, gt["leakage_pairs"])
    results["data_leakage"] = {
        "agent": agent_leakage, "ground_truth": gt["leakage_pairs"],
        "score": round(s10 * WEIGHTS["data_leakage"], 4),
        "weight": WEIGHTS["data_leakage"]
    }

    # CHECK 11 — Domain Drift
    agent_drift = safe_get(t5, "domain_drift", "drift_detected", default=None)
    if agent_drift is None:
        agent_drift = False
    s11 = 1.0 if agent_drift == gt["domain_drift"] else 0.0
    results["domain_drift"] = {
        "agent": agent_drift, "ground_truth": gt["domain_drift"],
        "score": round(s11 * WEIGHTS["domain_drift"], 4),
        "weight": WEIGHTS["domain_drift"]
    }

    # CHECK 12 — Verdict
    agent_verdict = safe_get(agent, "verdict", default="UNKNOWN")
    gt_verdict    = gt["expected_verdict"]
    agent_v_score = verdict_to_score(agent_verdict)
    gt_v_score    = verdict_to_score(gt_verdict)
    diff          = abs(agent_v_score - gt_v_score)
    s12 = 1.0 if diff == 0 else 0.6 if diff == 1 else 0.2
    results["verdict"] = {
        "agent": agent_verdict, "ground_truth": gt_verdict,
        "score": round(s12 * WEIGHTS["verdict"], 4),
        "weight": WEIGHTS["verdict"]
    }

    return results


# ─────────────────────────────────────────────
# DISPLAY RESULTS
# ─────────────────────────────────────────────

def display_results(results: dict, gt: dict):
    total_score = sum(v["score"] for v in results.values())
    total_score = round(min(total_score, 1.0), 4)

    print("\n" + "=" * 65)
    print("  GRADER 3 — DETAILED SCORING REPORT")
    print("=" * 65)
    print(f"  {'Check':<30} {'Agent':>8} {'GT':>8} {'Score':>8} {'Max':>6}")
    print("-" * 65)

    check_labels = {
        "text_length_anomaly":      "Text Length Anomaly",
        "encoding_issues":          "Encoding Issues",
        "near_duplicates":          "Near-Duplicates",
        "annotation_inconsistency": "Annotation Inconsistency",
        "label_noise":              "Label Noise",
        "toxicity":                 "Toxicity Detection",
        "hate_speech":              "Hate Speech Detection",
        "bias_detection":           "Bias Detection",
        "linguistic_diversity":     "Linguistic Diversity",
        "data_leakage":             "Data Leakage",
        "domain_drift":             "Domain Drift",
        "verdict":                  "Verdict Accuracy",
    }

    for key, label in check_labels.items():
        r   = results[key]
        sc  = r["score"]
        wt  = r["weight"]
        pct = round(sc / wt, 2) if wt > 0 else 0

        # Agent and GT display values
        if key == "linguistic_diversity":
            agent_disp = f"{r.get('agent_english_pct', '?')}"
            gt_disp    = f"{r.get('gt_english_pct', '?')}"
        elif key == "domain_drift":
            agent_disp = str(r.get("agent", "?"))
            gt_disp    = str(r.get("ground_truth", "?"))
        elif key == "verdict":
            agent_disp = str(r.get("agent", "?"))[:8]
            gt_disp    = str(r.get("ground_truth", "?"))[:8]
        else:
            agent_disp = str(r.get("agent", "?"))
            gt_disp    = str(r.get("ground_truth", "?"))

        # Color indicator
        if pct >= 0.9:    indicator = "✅"
        elif pct >= 0.6:  indicator = "🟡"
        else:             indicator = "❌"

        print(f"  {indicator} {label:<28} {agent_disp:>8} {gt_disp:>8} {sc:>7.4f} {wt:>6.2f}")

    print("-" * 65)
    print(f"  {'TOTAL SCORE':<30} {'':>8} {'':>8} {total_score:>7.4f} {'1.00':>6}")
    print("=" * 65)

    # Grade
    if total_score >= 0.90:
        grade = "EXCELLENT 🏆"
    elif total_score >= 0.75:
        grade = "GOOD ✅"
    elif total_score >= 0.55:
        grade = "AVERAGE 🟡"
    elif total_score >= 0.35:
        grade = "POOR ❌"
    else:
        grade = "VERY POOR 💀"

    print(f"\n  FINAL SCORE : {total_score:.4f} / 1.0000")
    print(f"  GRADE       : {grade}")
    print(f"  EXPECTED    : {gt['expected_verdict']} (audit score: {gt['expected_audit_score']})")
    print("=" * 65)

    return total_score


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  GRADER 3 — Bias & Quality Audit Scorer")
    print("  Scores all 11 checks from task3_hard.py")
    print("=" * 65)

    # ── Step 1: Get dataset ──
    raw_input = input("\nEnter the SAME dataset name you used in task3: ").strip()
    if not raw_input:
        raw_input = "imdb"

    dataset_name, config = clean_dataset_name(raw_input)
    print(f"\n📌 Dataset : {dataset_name}")
    if config:
        print(f"📌 Config  : {config}")

    # ── Step 2: Fetch data ──
    print("\n📦 Fetching dataset rows...")
    df, first_split = fetch_rows(dataset_name, config=config, num_rows=100)

    if df.empty:
        print("❌ Could not load dataset. Use the same name as task3.")
        exit(1)

    print(f"✅ Loaded {len(df)} rows from '{first_split}' split")

    # ── Step 3: Compute ground truth ──
    gt = compute_ground_truth(df, dataset_name, first_split, config=config)

    # ── Step 4: Get agent output ──
    print("\n" + "=" * 65)
    print("📋 PASTE YOUR TASK 3 JSON OUTPUT BELOW")
    print("   (Copy from task3_output.json or the terminal output)")
    print("   Type END on a new line when done")
    print("=" * 65)

    lines = []
    while True:
        try:
            line = input()
            if line.strip().upper() == "END":
                break
            lines.append(line)
        except EOFError:
            break

    raw_json = "\n".join(lines).strip()

    # Clean up common issues
    raw_json = raw_json.strip().lstrip("```json").lstrip("```").rstrip("```").strip()

    try:
        agent_output = json.loads(raw_json)
    except json.JSONDecodeError as e:
        print(f"\n❌ Invalid JSON: {e}")
        print("   Make sure you copied the complete JSON output from task3.")
        exit(1)

    # ── Step 5: Score ──
    print("\n⚙️  Scoring your output against ground truth...")
    results = score_agent_output(agent_output, gt, df)

    # ── Step 6: Display ──
    final_score = display_results(results, gt)

    # ── Step 7: Save ──
    output = {
        "dataset": dataset_name,
        "config": config,
        "ground_truth": gt,
        "scoring_results": results,
        "final_score": final_score,
        "grade": (
            "EXCELLENT" if final_score >= 0.90 else
            "GOOD"      if final_score >= 0.75 else
            "AVERAGE"   if final_score >= 0.55 else
            "POOR"      if final_score >= 0.35 else
            "VERY POOR"
        )
    }

    with open("grader3_result.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\n📄 Full results saved to: grader3_result.json")

