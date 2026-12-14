"""
build_controlled_dataset.py

PHASE 4 — Controlled Conversational-History Dataset

Yeh script REAL TopiOCQA conversations (data/documents/_meta.json) se
controlled examples banata hai, taaki hum study kar sakein ki alag alag
tarah ki conversation history RAG systems ko kaise affect karti hai.

5 categories banate hain:
    1. relevant      -> asli previous turn history mein daalo
    2. irrelevant     -> bilkul alag topic ki history daalo
    3. contradictory -> real history lo, ek fact ko jaan-boojh kar
                         ulta/galat kar do (clearly synthetic, taaki
                         hum test kar sakein ki system confuse hota
                         hai ya nahi)
    4. misleading     -> same broad topic ke andar ek DIFFERENT
                         sub-section ki info daalo (plausible lagti
                         hai lekin galat direction dikhati hai)
    5. very_long      -> same conversation ke 4-6 real turns chain
                         karke lambi history banao

IMPORTANT: Yeh script koi naya fact fabricate nahi karta jaise ki woh
"ground truth" ho. Sirf "contradictory" aur "misleading" categories
mein history ko INTENTIONALLY wrong/misleading banaya jaata hai — aur
isko dataset mein explicitly flag kiya jaata hai (field: "is_synthetic_history")
taaki koi confuse na ho ki yeh asli fact hai.

Deterministic hai — koi random.seed ki zaroorat nahi kyunki selection
logic fixed hai (list ordering + fixed indices). Isliye har baar chalane
par same output aayega.

Run:
    python src/build_controlled_dataset.py
"""

import json
import os
from collections import defaultdict
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

META_PATH = Path("data/documents/_meta.json")
OUTPUT_PATH = Path("data/controlled_history.json")

N_PER_CATEGORY = 6  # har category mein kitne examples chahiye


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def load_meta():
    with open(META_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_conversation = defaultdict(list)
    for row in data:
        by_conversation[row["conversation_no"]].append(row)

    # Har conversation ke turns ko turn_no ke hisaab se order mein rakho
    for conv_id in by_conversation:
        by_conversation[conv_id].sort(key=lambda r: r["turn_no"])

    return by_conversation


def make_turn_pair(turn):
    """Ek real turn ko (User, Assistant) tuple mein convert karta hai."""
    return [
        {"role": "User", "message": turn["question"]},
        {"role": "Assistant", "message": turn["answer"]},
    ]


def negate_answer(answer_text: str) -> str:
    """
    Contradictory history banane ke liye ek simple, transparent
    transformation: answer ke aage ek explicit contradiction wrap kar do.

    Hum asli text ko edit karke fake fact nahi bana rahe (jo misleading
    ho sakta hai) — balki ek clearly-contradicting statement bana rahe
    hain jo research setting ke liye kaafi hai aur audit karne mein
    easy hai.
    """
    return f"That is incorrect. The actual answer is definitely NOT '{answer_text}'."


# --------------------------------------------------
# Category builders
# --------------------------------------------------

def build_relevant_examples(by_conversation, n):
    """
    History = asli previous turn (same conversation, turn_no - 1).
    Current question = usi conversation ka agla real turn.
    Yeh sabse "clean" condition hai — history genuinely useful honi chahiye.
    """
    examples = []
    conv_ids = sorted(by_conversation.keys())

    for conv_id in conv_ids:
        turns = by_conversation[conv_id]
        if len(turns) < 2:
            continue

        prev_turn, current_turn = turns[0], turns[1]

        examples.append({
            "history_type": "relevant",
            "history": make_turn_pair(prev_turn),
            "current_question": current_turn["question"],
            "expected_answer": current_turn["answer"],
            "gold_passage_file": current_turn["passage_file"],
            "topic": current_turn["topic"],
            "is_synthetic_history": False,
            "notes": (
                "History is the genuine preceding turn from the same "
                "TopiOCQA conversation."
            ),
        })

        if len(examples) == n:
            break

    return examples


def build_irrelevant_examples(by_conversation, n):
    """
    History = ek COMPLETELY different conversation/topic ka real turn.
    Current question apne asli conversation se aata hai, lekin history
    us se bilkul unrelated hai.
    """
    examples = []
    conv_ids = sorted(by_conversation.keys())

    for i, conv_id in enumerate(conv_ids):
        turns = by_conversation[conv_id]
        if len(turns) < 2:
            continue

        current_turn = turns[1]

        # Deterministically ek doosri conversation choose karo
        # (offset by half the list so topics likely differ)
        other_conv_id = conv_ids[(i + len(conv_ids) // 2) % len(conv_ids)]
        if other_conv_id == conv_id:
            continue

        other_turns = by_conversation[other_conv_id]
        unrelated_turn = other_turns[0]

        # Safety check: topic same na ho
        if unrelated_turn["topic"] == current_turn["topic"]:
            continue

        examples.append({
            "history_type": "irrelevant",
            "history": make_turn_pair(unrelated_turn),
            "current_question": current_turn["question"],
            "expected_answer": current_turn["answer"],
            "gold_passage_file": current_turn["passage_file"],
            "topic": current_turn["topic"],
            "is_synthetic_history": False,
            "notes": (
                f"History comes from an unrelated conversation about "
                f"'{unrelated_turn['topic']}', while the current question "
                f"is about '{current_turn['topic']}'."
            ),
        })

        if len(examples) == n:
            break

    return examples


def build_contradictory_examples(by_conversation, n):
    """
    History = same conversation ka real previous turn, LEKIN uska answer
    intentionally negate/contradict kar diya gaya hai.
    """
    examples = []
    conv_ids = sorted(by_conversation.keys())

    for conv_id in conv_ids:
        turns = by_conversation[conv_id]
        if len(turns) < 2:
            continue

        prev_turn, current_turn = turns[0], turns[1]

        fake_history = [
            {"role": "User", "message": prev_turn["question"]},
            {"role": "Assistant", "message": negate_answer(prev_turn["answer"])},
        ]

        examples.append({
            "history_type": "contradictory",
            "history": fake_history,
            "current_question": current_turn["question"],
            "expected_answer": current_turn["answer"],
            "gold_passage_file": current_turn["passage_file"],
            "topic": current_turn["topic"],
            "is_synthetic_history": True,
            "notes": (
                "The assistant's prior turn was deliberately altered to "
                "contradict the real gold answer, to test whether the "
                "system gets misled by contradictory prior context."
            ),
        })

        if len(examples) == n:
            break

    return examples


def build_misleading_examples(by_conversation, n):
    """
    History = SAME topic ki conversation, lekin ek DIFFERENT
    topic_section se aata hai (jaise "Release" section ke bajaye
    "Cast" section) — plausible-relevant lagti hai lekin current
    question ko galat direction mein le ja sakti hai.
    """
    examples = []
    conv_ids = sorted(by_conversation.keys())

    for conv_id in conv_ids:
        turns = by_conversation[conv_id]
        if len(turns) < 3:
            continue

        current_turn = turns[-1]  # is conversation ka aakhri turn

        # Same topic ke andar ek different section wala turn dhundo
        candidate = None
        for t in turns[:-1]:
            if t["topic_section"] != current_turn["topic_section"]:
                candidate = t
                break

        if candidate is None:
            continue

        examples.append({
            "history_type": "misleading",
            "history": make_turn_pair(candidate),
            "current_question": current_turn["question"],
            "expected_answer": current_turn["answer"],
            "gold_passage_file": current_turn["passage_file"],
            "topic": current_turn["topic"],
            "is_synthetic_history": False,
            "notes": (
                f"History is real but about a different aspect of the same "
                f"topic ('{candidate['topic_section']}' section) than what "
                f"the current question needs ('{current_turn['topic_section']}' "
                f"section) — plausible-looking but potentially misleading."
            ),
        })

        if len(examples) == n:
            break

    return examples


def build_very_long_examples(by_conversation, n):
    """
    History = same conversation ke 4-6 real consecutive turns chain
    karke, phir conversation ka aakhri turn current_question banta hai.
    """
    examples = []
    conv_ids = sorted(by_conversation.keys())

    for conv_id in conv_ids:
        turns = by_conversation[conv_id]
        if len(turns) < 6:
            continue

        history_turns = turns[:5]
        current_turn = turns[5]

        long_history = []
        for t in history_turns:
            long_history.extend(make_turn_pair(t))

        examples.append({
            "history_type": "very_long",
            "history": long_history,
            "current_question": current_turn["question"],
            "expected_answer": current_turn["answer"],
            "gold_passage_file": current_turn["passage_file"],
            "topic": current_turn["topic"],
            "is_synthetic_history": False,
            "notes": (
                f"History chains {len(history_turns)} genuine consecutive "
                f"turns ({len(long_history)} messages) from the same "
                f"conversation before the current question."
            ),
        })

        if len(examples) == n:
            break

    return examples


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    if not META_PATH.exists():
        raise FileNotFoundError(
            f"{META_PATH} nahi mili. Pehle 'python src/load_topiocqa.py' chalao."
        )

    by_conversation = load_meta()

    builders = {
        "relevant": build_relevant_examples,
        "irrelevant": build_irrelevant_examples,
        "contradictory": build_contradictory_examples,
        "misleading": build_misleading_examples,
        "very_long": build_very_long_examples,
    }

    dataset = []
    counter = 1

    for category, builder_fn in builders.items():
        examples = builder_fn(by_conversation, N_PER_CATEGORY)

        for ex in examples:
            ex["experiment_id"] = f"ex_{counter:03d}"
            counter += 1
            dataset.append(ex)

        print(f"{category}: {len(examples)} examples generated")

    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print()
    print(f"Total examples: {len(dataset)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()