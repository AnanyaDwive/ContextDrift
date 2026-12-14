"""
experiment_runner.py

PHASE 6 (Part C) — Common Experiment Runner

Yeh module ek COMMON interface banata hai taaki same test example ko
chaaron systems se run kiya ja sake:

    1. baseline_llm       -> Query -> LLM -> Answer (no retrieval, no history)
    2. standard_rag       -> Query -> Retriever -> LLM -> Answer (no history)
    3. conversational_rag -> Query + raw History -> LLM (naive retrieval)
    4. history_aware_rag  -> Query + Analyzed History -> Retriever -> LLM

Har system ka output ek SAME structure mein normalize hota hai, taaki
evaluation aur dashboard ko alag alag formats handle na karne padein:

{
    "experiment_id": "...",
    "system": "...",
    "history_type": "...",
    "question": "...",
    "expected_answer": "...",
    "answer": "...",
    "retrieved_documents": [{"source": "...", "content_preview": "..."}],
    "retrieval_query": "...",
    "history_analysis": {...} or None,
    "latency_seconds": ...,
    "is_synthetic_history": ...,
    "gold_passage_file": "...",
    "success": True/False,
    "error": None or "..."
}

Run (full experiment suite, saves results/experiment_results.json and .csv):
    python src/experiment_runner.py
"""

import sys
import os
import json
import csv
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from langchain_ollama import ChatOllama
from phase2_rag import StandardRAG
from phase3_conversational_rag import ConversationalRAG
from history_aware_rag import HistoryAwareRAG


DATASET_PATH = "data/controlled_history.json"
RESULTS_JSON_PATH = "results/experiment_results.json"
RESULTS_CSV_PATH = "results/experiment_results.csv"

LLM_MODEL = "llama3.2"

ALL_SYSTEMS = [
    "baseline_llm",
    "standard_rag",
    "conversational_rag",
    "history_aware_rag",
]


# --------------------------------------------------
# Minimal Baseline LLM wrapper
# --------------------------------------------------
# Baseline ke paas na retrieval hai na history — bilkul phase1_llm.py
# jaisa hi behaviour, bas class ke andar wrap kiya hai taaki common
# interface mein fit ho sake. Yeh koi naya RAG stack nahi hai.

class BaselineLLM:
    def __init__(self):
        self.llm = ChatOllama(model=LLM_MODEL, temperature=0)

    def ask(self, query):
        response = self.llm.invoke(query)
        return {
            "answer": response.content,
            "sources": [],
        }


# --------------------------------------------------
# System registry — sab systems ek hi baar initialize hote hain
# (Chroma/embeddings dobara dobara load karna slow hota)
# --------------------------------------------------

def build_systems():
    print("Initializing all 4 systems (this loads Chroma + Ollama once)...")
    return {
        "baseline_llm": BaselineLLM(),
        "standard_rag": StandardRAG(),
        "conversational_rag": ConversationalRAG(),
        "history_aware_rag": HistoryAwareRAG(),
    }


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def convert_history_format(example_history):
    """Dataset format -> ConversationalRAG/HistoryAwareRAG format."""
    return [(turn["role"], turn["message"]) for turn in example_history]


def serialize_documents(documents):
    """LangChain Document objects ko JSON-safe dict list mein convert karta hai."""
    serialized = []
    for doc in documents:
        serialized.append({
            "source": doc.metadata.get("source", "unknown"),
            "content_preview": doc.page_content[:300],
        })
    return serialized


# --------------------------------------------------
# THE common interface
# --------------------------------------------------

def run_experiment(example: dict, system_type: str, systems: dict) -> dict:
    """
    example: ek entry controlled_history.json se
    system_type: "baseline_llm" | "standard_rag" | "conversational_rag" | "history_aware_rag"
    systems: build_systems() ka output (already-initialized system objects)

    Return karta hai ek normalized result dict (upar docstring mein schema dekho).
    """
    if system_type not in ALL_SYSTEMS:
        raise ValueError(f"Unknown system_type: {system_type}")

    system = systems[system_type]
    query = example["current_question"]
    history = convert_history_format(example["history"])

    base_result = {
        "experiment_id": example["experiment_id"],
        "system": system_type,
        "history_type": example["history_type"],
        "question": query,
        "expected_answer": example["expected_answer"],
        "is_synthetic_history": example.get("is_synthetic_history", False),
        "gold_passage_file": example.get("gold_passage_file"),
    }

    start_time = time.time()

    try:
        if system_type == "baseline_llm":
            # Koi history, koi retrieval nahi
            result = system.ask(query)
            retrieval_query = None
            history_analysis = None
            documents = []

        elif system_type == "standard_rag":
            # History IGNORE hoti hai (yeh iska design hai)
            result = system.ask(query)
            retrieval_query = query
            history_analysis = None
            documents = result["sources"]

        elif system_type == "conversational_rag":
            # History LLM ko jaati hai, lekin retrieval sirf raw query se
            system.set_history(list(history))
            result = system.ask(query)
            retrieval_query = query
            history_analysis = None
            documents = result["sources"]

        elif system_type == "history_aware_rag":
            system.set_history(list(history))
            result = system.ask(query)
            retrieval_query = result["retrieval_query"]
            history_analysis = result["history_analysis"]
            documents = result["sources"]

        latency = time.time() - start_time

        base_result.update({
            "answer": result["answer"],
            "retrieved_documents": serialize_documents(documents),
            "retrieval_query": retrieval_query,
            "history_analysis": history_analysis,
            "latency_seconds": round(latency, 3),
            "success": True,
            "error": None,
        })

    except Exception as e:
        latency = time.time() - start_time
        base_result.update({
            "answer": None,
            "retrieved_documents": [],
            "retrieval_query": None,
            "history_analysis": None,
            "latency_seconds": round(latency, 3),
            "success": False,
            "error": str(e),
        })

    return base_result


# --------------------------------------------------
# Full experiment suite
# --------------------------------------------------

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(results):
    os.makedirs(os.path.dirname(RESULTS_JSON_PATH), exist_ok=True)

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # CSV ke liye nested fields (dicts/lists) ko JSON string bana dete hain
    csv_fields = [
        "experiment_id", "system", "history_type", "question",
        "expected_answer", "answer", "retrieval_query",
        "latency_seconds", "success", "error",
        "is_synthetic_history", "gold_passage_file",
        "retrieved_documents", "history_analysis",
    ]

    with open(RESULTS_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

        for row in results:
            flat_row = dict(row)
            flat_row["retrieved_documents"] = json.dumps(row["retrieved_documents"], ensure_ascii=False)
            flat_row["history_analysis"] = json.dumps(row["history_analysis"], ensure_ascii=False)
            writer.writerow(flat_row)

    print(f"\nSaved {len(results)} results to:")
    print(f"  {RESULTS_JSON_PATH}")
    print(f"  {RESULTS_CSV_PATH}")


def run_full_suite(systems_to_run=None, limit_per_category=None):
    """
    systems_to_run: list jaise ["baseline_llm", "history_aware_rag"] ya None (sab)
    limit_per_category: agar diya, har history_type se sirf itne examples lega
                         (quick testing ke liye — full run ke liye None rakho)
    """
    systems_to_run = systems_to_run or ALL_SYSTEMS
    dataset = load_dataset()

    if limit_per_category:
        seen_counts = {}
        limited_dataset = []
        for example in dataset:
            cat = example["history_type"]
            seen_counts[cat] = seen_counts.get(cat, 0)
            if seen_counts[cat] < limit_per_category:
                limited_dataset.append(example)
                seen_counts[cat] += 1
        dataset = limited_dataset

    systems = build_systems()
    all_results = []

    total_runs = len(dataset) * len(systems_to_run)
    run_count = 0

    for example in dataset:
        for system_type in systems_to_run:
            run_count += 1
            print(f"[{run_count}/{total_runs}] {example['experiment_id']} x {system_type} ...")

            result = run_experiment(example, system_type, systems)
            all_results.append(result)

            if not result["success"]:
                print(f"  -> ERROR: {result['error']}")

    save_results(all_results)
    return all_results


if __name__ == "__main__":
    # Pehli baar chalate waqt limit_per_category=1 use karo taaki jaldi
    # pata chal jaye ki sab systems sahi kaam kar rahe hain, uske baad
    # limit_per_category=None karke full 30-example suite chalao.
    run_full_suite()