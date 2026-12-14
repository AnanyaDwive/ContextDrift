"""
evaluation.py

PHASE 6 (Part D) — Evaluation

Yeh module results/experiment_results.json ko padhta hai aur nikaalta hai:

1. Answer correctness (automatic heuristic — LLM-as-judge NAHI use kiya,
   jaisa requirement mein tha. Substring + token-overlap based check hai,
   jo simple lekin transparent/reproducible hai.)
2. Abstention rate (kitni baar system honestly "I don't know" bola)
3. Retrieval quality (kya gold passage retrieved documents mein tha)
4. Context Drift Rate (error rate — history ki wajah se galat answer)
5. Ek comparison table: system x history_type

IMPORTANT LIMITATION (explicitly acknowledge karo report mein):
Automatic correctness check ek APPROXIMATION hai — yeh exact-match/
overlap based hai, semantic understanding nahi karta. Isliye yeh module
ek "manual_labeling_template.csv" bhi banata hai jisme koi insaan
(tumhare team ka member) har answer ko manually correct/incorrect mark
kar sakta hai — jo requirement mein explicitly manga gaya tha
("manually labeled ground-truth test set").

Run:
    python src/evaluation.py
"""

import json
import csv
import os
import re
from collections import defaultdict

RESULTS_PATH = "results/experiment_results.json"
SUMMARY_CSV_PATH = "results/evaluation_summary.csv"
MANUAL_TEMPLATE_PATH = "results/manual_labeling_template.csv"

ABSTENTION_PHRASES = [
    "i don't know", "i do not know", "don't have enough information",
    "cannot determine", "not enough information", "unrelated",
    "does not mention", "no information", "cannot be found",
    "context does not", "unable to determine",
]


# --------------------------------------------------
# Text helpers
# --------------------------------------------------

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_abstention(answer: str) -> bool:
    if not answer:
        return True
    norm = normalize(answer)
    return any(phrase in norm for phrase in ABSTENTION_PHRASES)


# --------------------------------------------------
# Correctness heuristic (automatic, approximate)
# --------------------------------------------------

def check_correctness(answer: str, expected_answer: str) -> bool:
    """
    APPROXIMATE automatic check:
    - Agar expected_answer "UNANSWERABLE" hai, to correct maana jaata hai
      sirf agar system ne genuinely abstain kiya (honest "I don't know").
    - Warna: expected_answer ka normalized text agar answer ke andar
      substring ki tarah milta hai -> correct.
    - Nahi to: expected_answer ke "significant words" (4+ letters) ka
      kitna fraction answer mein present hai, agar >=60% to correct.

    Yeh EXACT nahi hai — semantic paraphrasing ("18 December 2017" vs
    "December 18th, 2017") ko miss kar sakta hai. Isliye manual labeling
    template bhi generate hoti hai isi script se.
    """
    if not answer:
        return False

    if expected_answer.strip().upper() == "UNANSWERABLE":
        return is_abstention(answer)

    norm_answer = normalize(answer)
    norm_expected = normalize(expected_answer)

    if not norm_expected:
        return False

    if norm_expected in norm_answer:
        return True

    expected_tokens = {w for w in norm_expected.split() if len(w) >= 4}
    if not expected_tokens:
        return norm_expected in norm_answer

    answer_tokens = set(norm_answer.split())
    overlap = expected_tokens & answer_tokens

    return (len(overlap) / len(expected_tokens)) >= 0.6


# --------------------------------------------------
# Retrieval quality
# --------------------------------------------------

def check_retrieval_hit(result: dict):
    """
    Return True/False agar gold_passage_file retrieved_documents mein
    mila, ya None agar yeh system retrieval hi nahi karta (baseline_llm)
    ya gold_passage_file missing hai.
    """
    if result["system"] == "baseline_llm":
        return None

    gold_file = result.get("gold_passage_file")
    if not gold_file:
        return None

    retrieved_sources = [
        os.path.basename(doc["source"]) for doc in result.get("retrieved_documents", [])
    ]

    return gold_file in retrieved_sources


# --------------------------------------------------
# Aggregation
# --------------------------------------------------

def compute_metrics(results):
    """
    Har (system, history_type) group ke liye metrics compute karta hai.
    Return karta hai ek dict: {(system, history_type): {metrics...}}
    """
    groups = defaultdict(list)
    for r in results:
        groups[(r["system"], r["history_type"])].append(r)

    metrics = {}

    for key, group_results in groups.items():
        total = len(group_results)
        successful = [r for r in group_results if r["success"]]

        correct_count = sum(
            1 for r in successful if check_correctness(r["answer"], r["expected_answer"])
        )
        abstention_count = sum(
            1 for r in successful if is_abstention(r["answer"])
        )

        retrieval_hits = [check_retrieval_hit(r) for r in successful]
        retrieval_hits = [h for h in retrieval_hits if h is not None]

        accuracy = correct_count / total if total else 0.0
        context_drift_rate = 1 - accuracy  # error rate under this history condition
        abstention_rate = abstention_count / total if total else 0.0
        retrieval_hit_rate = (
            sum(retrieval_hits) / len(retrieval_hits) if retrieval_hits else None
        )
        avg_latency = (
            sum(r["latency_seconds"] for r in successful) / len(successful)
            if successful else None
        )
        failure_count = total - len(successful)

        metrics[key] = {
            "system": key[0],
            "history_type": key[1],
            "total_examples": total,
            "accuracy": round(accuracy, 3),
            "context_drift_rate": round(context_drift_rate, 3),
            "abstention_rate": round(abstention_rate, 3),
            "retrieval_hit_rate": round(retrieval_hit_rate, 3) if retrieval_hit_rate is not None else None,
            "avg_latency_seconds": round(avg_latency, 2) if avg_latency is not None else None,
            "failure_count": failure_count,
        }

    return metrics


# --------------------------------------------------
# Reporting
# --------------------------------------------------

def print_comparison_table(metrics, systems, history_types, metric_name, title):
    print(f"\n{title}")
    header = f"{'History Type':<15}" + "".join(f"{s:>20}" for s in systems)
    print(header)
    print("-" * len(header))

    for ht in history_types:
        row = f"{ht:<15}"
        for s in systems:
            key = (s, ht)
            value = metrics.get(key, {}).get(metric_name)
            if value is None:
                row += f"{'N/A':>20}"
            else:
                row += f"{value:>20}"
        print(row)


def save_summary_csv(metrics):
    os.makedirs(os.path.dirname(SUMMARY_CSV_PATH), exist_ok=True)

    fieldnames = [
        "system", "history_type", "total_examples", "accuracy",
        "context_drift_rate", "abstention_rate", "retrieval_hit_rate",
        "avg_latency_seconds", "failure_count",
    ]

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics.values():
            writer.writerow(row)

    print(f"\nSaved summary metrics to: {SUMMARY_CSV_PATH}")


def save_manual_labeling_template(results):
    """
    Ek CSV banata hai jisme har row ek (example, system) result hai,
    aur ek khaali column "manual_correct" hai jise koi insaan bhar sakta
    hai (1 = correct, 0 = incorrect, ? = unsure). Yeh automatic heuristic
    ka independent check hoga.
    """
    os.makedirs(os.path.dirname(MANUAL_TEMPLATE_PATH), exist_ok=True)

    fieldnames = [
        "experiment_id", "system", "history_type", "question",
        "expected_answer", "answer", "automatic_correctness_guess",
        "manual_correct",
    ]

    with open(MANUAL_TEMPLATE_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            auto_guess = check_correctness(r["answer"], r["expected_answer"]) if r["success"] else False
            writer.writerow({
                "experiment_id": r["experiment_id"],
                "system": r["system"],
                "history_type": r["history_type"],
                "question": r["question"],
                "expected_answer": r["expected_answer"],
                "answer": r["answer"],
                "automatic_correctness_guess": auto_guess,
                "manual_correct": "",  # yahan tumhari team manually fill karegi
            })

    print(f"Saved manual labeling template to: {MANUAL_TEMPLATE_PATH}")
    print("(Open in Excel/Sheets, fill 'manual_correct' column with 1 or 0 for each row)")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    systems = sorted(set(r["system"] for r in results))
    history_types = sorted(set(r["history_type"] for r in results))

    metrics = compute_metrics(results)

    print_comparison_table(metrics, systems, history_types, "accuracy", "ACCURACY (automatic heuristic, higher = better)")
    print_comparison_table(metrics, systems, history_types, "context_drift_rate", "CONTEXT DRIFT RATE (error rate, lower = better)")
    print_comparison_table(metrics, systems, history_types, "abstention_rate", "ABSTENTION RATE (honest 'I don't know', higher isn't always bad)")
    print_comparison_table(metrics, systems, history_types, "retrieval_hit_rate", "RETRIEVAL HIT RATE (gold passage found, higher = better)")
    print_comparison_table(metrics, systems, history_types, "avg_latency_seconds", "AVG LATENCY (seconds, lower = better)")

    save_summary_csv(metrics)
    save_manual_labeling_template(results)

    print("\nIMPORTANT: 'accuracy' above is from an automatic approximate")
    print("heuristic (substring/token overlap), NOT a semantic judge.")
    print("Use manual_labeling_template.csv for a more reliable ground-truth check.")


if __name__ == "__main__":
    main()