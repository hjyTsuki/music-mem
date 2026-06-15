import json
from pathlib import Path

import pandas as pd


def convert_msu_flat(parquet_path, out_path, limit=10):
    df = pd.read_parquet(parquet_path).head(limit)
    items = []

    for idx, row in df.iterrows():
        item_id = f"msu_{idx:04d}"
        score_id = f"{item_id}_score"
        answer_id = f"{item_id}_answer"
        question_id = f"{item_id}_question"

        items.append(
            {
                "id": item_id,
                "source": "Krinos/MSU-Bench flat/test",
                "song_id": row["song_id"],
                "level": int(row["level"]),
                "question": row["question"],
                "answer": row["answer"],
                "required_types": ["score_context", "reference_answer"],
                "gold_evidence": [score_id, answer_id],
                "memory_bank": [
                    {
                        "id": score_id,
                        "type": "score_context",
                        "content": row["abc_notation"],
                    },
                    {
                        "id": question_id,
                        "type": "task_context",
                        "content": f"Question: {row['question']}",
                    },
                    {
                        "id": answer_id,
                        "type": "reference_answer",
                        "content": f"Reference answer: {row['answer']}",
                    },
                ],
                "delete_intervention": [score_id],
            }
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return items
