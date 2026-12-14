"""
Prepare a manageable TopiOCQA knowledge base.

Uses the TopiOCQA validation JSONL directly because the Hugging Face
dataset repository uses a legacy dataset script.

Selects 30 complete conversations and extracts their Gold_passage
texts as the local RAG knowledge base.

Run from repo root:

    python src/load_topiocqa.py
"""

import os
import json
from datasets import load_dataset


N_CONVERSATIONS = 30

OUTPUT_DIR = os.path.join(
    "data",
    "documents"
)

VALID_URL = (
    "https://huggingface.co/datasets/McGill-NLP/TopiOCQA/"
    "resolve/main/data/topiocqa_valid.jsonl"
)


def main():

    print("Loading TopiOCQA validation data...")

    ds = load_dataset(
        "json",
        data_files={
            "validation": VALID_URL
        }
    )

    data = ds["validation"]

    print(f"Total validation records: {len(data)}")

    # --------------------------------------------------
    # Select 30 complete conversations
    # --------------------------------------------------

    conversation_ids = []

    for row in data:

        conversation_no = row["Conversation_no"]

        if conversation_no not in conversation_ids:

            conversation_ids.append(
                conversation_no
            )

        if len(conversation_ids) == N_CONVERSATIONS:
            break

    selected_rows = [
        row
        for row in data
        if row["Conversation_no"] in conversation_ids
    ]

    print(
        f"Selected {len(conversation_ids)} conversations "
        f"with {len(selected_rows)} total turns."
    )

    # --------------------------------------------------
    # Create output directory
    # --------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------
    # Extract unique Gold passages
    # --------------------------------------------------

    seen_passages = {}

    conversations_meta = []

    for row in selected_rows:

        gold_passage = row.get(
            "Gold_passage"
        )

        if not gold_passage:
            continue

        passage_text = gold_passage.get(
            "text",
            ""
        ).strip()

        if not passage_text:
            continue

        # Save each unique passage only once
        if passage_text not in seen_passages:

            filename = (
                f"passage_{len(seen_passages):04d}.txt"
            )

            filepath = os.path.join(
                OUTPUT_DIR,
                filename
            )

            with open(
                filepath,
                "w",
                encoding="utf-8"
            ) as f:

                f.write(passage_text)

            seen_passages[passage_text] = filename

        else:

            filename = seen_passages[
                passage_text
            ]

        # Save information needed later for evaluation
        conversations_meta.append(
            {
                "conversation_no":
                    row["Conversation_no"],

                "turn_no":
                    row["Turn_no"],

                "question":
                    row["Question"],

                "answer":
                    row["Answer"],

                "topic":
                    row["Topic"],

                "topic_section":
                    row["Topic_section"],

                "passage_file":
                    filename
            }
        )

    # --------------------------------------------------
    # Save metadata
    # --------------------------------------------------

    metadata_path = os.path.join(
        OUTPUT_DIR,
        "_meta.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            conversations_meta,
            f,
            indent=2,
            ensure_ascii=False
        )

    print()
    print("Done!")
    print(
        f"Conversations: {len(conversation_ids)}"
    )
    print(
        f"Turns: {len(conversations_meta)}"
    )
    print(
        f"Unique passages: {len(seen_passages)}"
    )
    print(
        f"Saved to: {OUTPUT_DIR}/"
    )


if __name__ == "__main__":
    main()