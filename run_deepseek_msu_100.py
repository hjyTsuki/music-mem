import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from src.agent_methods import memory_evidence_chain_pipeline, no_memory_answer, topk_rag_baseline
from src.judge import judge_equivalence
from src.mem_usage import (
    extract_ids_from_evidence,
    extract_ids_from_parsed,
    extract_ids_from_text,
    memory_usage,
)


def normalize(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def is_correct(prediction, gold):
    pred = normalize(prediction)
    ref = normalize(gold)
    if not pred or not ref:
        return False
    return pred == ref or ref in pred or pred in ref


def build_memory(row, idx):
    return {
        "id": f"mem_{idx:04d}",
        "song_id": row["song_id"],
        "level": int(row["level"]),
        "question": row["question"],
        "answer": row["answer"],
        "summary": (
            f"Past MSU-Bench example. Level {int(row['level'])}. "
            f"Question: {row['question']} Answer: {row['answer']}"
        ),
    }


def load_existing(out_path):
    path = Path(out_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run(
    parquet_path,
    train_count,
    test_count,
    out_path,
    top_k,
    retriever,
    use_judge,
    resume,
    dependence_check,
):
    df = pd.read_parquet(parquet_path)
    train_df = df.head(train_count)
    test_df = df.iloc[train_count : train_count + test_count]

    memories = [build_memory(row, idx) for idx, row in train_df.iterrows()]
    results = load_existing(out_path) if resume else []
    completed = {item["index"] for item in results}

    for offset, (_, row) in enumerate(test_df.iterrows(), start=1):
        index = int(train_count + offset - 1)
        if index in completed:
            print(f"[{offset}/{test_count}] skip index={index}")
            continue

        print(f"[{offset}/{test_count}] index={index} | {row['song_id']} | level={int(row['level'])}")
        baseline = topk_rag_baseline(row, memories, top_k=top_k, retriever=retriever)
        ours = memory_evidence_chain_pipeline(
            row, memories, top_k=top_k, retriever=retriever
        )
        no_memory = None
        if dependence_check:
            no_memory = no_memory_answer(row)

        baseline_string_correct = is_correct(baseline["answer"], row["answer"])
        ours_string_correct = is_correct(ours["answer"], row["answer"])
        no_memory_string_correct = (
            is_correct(no_memory["answer"], row["answer"]) if no_memory else None
        )

        baseline_judge = None
        ours_judge = None
        no_memory_judge = None
        baseline_no_memory_equivalence_judge = None
        if use_judge:
            baseline_judge = judge_equivalence(
                row["question"], row["answer"], baseline["answer"]
            )
            ours_judge = judge_equivalence(row["question"], row["answer"], ours["answer"])
            if no_memory:
                no_memory_judge = judge_equivalence(
                    row["question"], row["answer"], no_memory["answer"]
                )
                baseline_no_memory_equivalence_judge = judge_equivalence(
                    row["question"], no_memory["answer"], baseline["answer"]
                )

        baseline_retrieved_ids = [
            item["memory"]["id"] for item in baseline["retrieved"]
        ]
        ours_retrieved_ids = [item["memory"]["id"] for item in ours["retrieved"]]

        baseline_cited_ids = sorted(
            set(extract_ids_from_parsed(baseline["parsed"]) + extract_ids_from_text(baseline["raw"]))
        )
        ours_cited_ids = sorted(
            set(
                extract_ids_from_evidence(ours.get("evidence"))
                + extract_ids_from_parsed(ours["parsed"])
                + extract_ids_from_text(ours["raw"])
            )
        )
        baseline_mem_usage = memory_usage(baseline_retrieved_ids, baseline_cited_ids)
        ours_mem_usage = memory_usage(ours_retrieved_ids, ours_cited_ids)

        result = {
            "index": index,
            "song_id": row["song_id"],
            "level": int(row["level"]),
            "question": row["question"],
            "gold": row["answer"],
            "baseline_method": "topk_embedded_rag",
            "ours_method": "topk_embedded_memory_evidence_chain",
            "retriever": retriever,
            "baseline_answer": baseline["answer"],
            "ours_answer": ours["answer"],
            "no_memory_answer": no_memory["answer"] if no_memory else None,
            "baseline_string_correct": baseline_string_correct,
            "ours_string_correct": ours_string_correct,
            "no_memory_string_correct": no_memory_string_correct,
            "baseline_judge": baseline_judge,
            "ours_judge": ours_judge,
            "no_memory_judge": no_memory_judge,
            "baseline_no_memory_equivalence_judge": baseline_no_memory_equivalence_judge,
            "baseline_no_memory_equivalent": (
                baseline_no_memory_equivalence_judge["equivalent"]
                if baseline_no_memory_equivalence_judge
                else None
            ),
            "baseline_correct": (
                baseline_judge["equivalent"] if baseline_judge else baseline_string_correct
            ),
            "ours_correct": ours_judge["equivalent"] if ours_judge else ours_string_correct,
            "no_memory_correct": (
                no_memory_judge["equivalent"]
                if no_memory_judge
                else no_memory_string_correct
            ),
            "baseline_retrieved_memory_ids": baseline_retrieved_ids,
            "ours_retrieved_memory_ids": ours_retrieved_ids,
            "baseline_mem_usage": baseline_mem_usage,
            "ours_mem_usage": ours_mem_usage,
            "baseline_raw": baseline["raw"],
            "ours_raw": ours["raw"],
            "no_memory_raw": no_memory["raw"] if no_memory else None,
            "baseline_json": baseline["parsed"],
            "ours_json": ours["parsed"],
            "no_memory_json": no_memory["parsed"] if no_memory else None,
            "ours_verify_raw": ours.get("verify_raw"),
            "ours_verify_json": ours.get("verify_parsed"),
            "ours_evidence": ours.get("evidence"),
            "ours_evidence_raw": ours.get("evidence_raw"),
            "ours_exited": ours.get("exited", False),
        }
        results.append(result)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(out_path).open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def summarize(results):
    total = len(results)
    baseline = sum(item["baseline_correct"] for item in results)
    ours = sum(item["ours_correct"] for item in results)
    baseline_string = sum(item.get("baseline_string_correct", False) for item in results)
    ours_string = sum(item.get("ours_string_correct", False) for item in results)
    judged = sum(item.get("baseline_judge") is not None for item in results)
    dependence_checked = sum(
        item.get("baseline_no_memory_equivalent") is not None for item in results
    )
    baseline_no_memory_equiv = sum(
        item.get("baseline_no_memory_equivalent") is True for item in results
    )
    no_memory_correct = sum(item.get("no_memory_correct") is True for item in results)
    changed = sum(item["baseline_answer"] != item["ours_answer"] for item in results)
    exited = sum(item.get("ours_exited", False) for item in results)
    sufficient = sum(not item.get("ours_exited", False) for item in results)
    baseline_used = sum(
        item.get("baseline_mem_usage", {}).get("used_any_memory", False)
        for item in results
    )
    ours_used = sum(
        item.get("ours_mem_usage", {}).get("used_any_memory", False)
        for item in results
    )
    baseline_usage_rate = sum(
        item.get("baseline_mem_usage", {}).get("usage_rate", 0.0)
        for item in results
    )
    ours_usage_rate = sum(
        item.get("ours_mem_usage", {}).get("usage_rate", 0.0)
        for item in results
    )
    baseline_precision = sum(
        item.get("baseline_mem_usage", {}).get("citation_precision", 0.0)
        for item in results
    )
    ours_precision = sum(
        item.get("ours_mem_usage", {}).get("citation_precision", 0.0)
        for item in results
    )
    return {
        "total": total,
        "judge_items": judged,
        "dependence_checked_items": dependence_checked,
        "baseline_accuracy": baseline / total if total else 0,
        "ours_accuracy": ours / total if total else 0,
        "no_memory_accuracy": no_memory_correct / total if total else None,
        "baseline_string_accuracy": baseline_string / total if total else 0,
        "ours_string_accuracy": ours_string / total if total else 0,
        "answer_changed_rate": changed / total if total else 0,
        "ours_exit_rate": exited / total if total else 0,
        "ours_evidence_sufficient_rate": sufficient / total if total else 0,
        "baseline_memory_use_rate": baseline_used / total if total else 0,
        "ours_memory_use_rate": ours_used / total if total else 0,
        "baseline_avg_retrieved_usage_rate": baseline_usage_rate / total if total else 0,
        "ours_avg_retrieved_usage_rate": ours_usage_rate / total if total else 0,
        "baseline_citation_precision": baseline_precision / total if total else 0,
        "ours_citation_precision": ours_precision / total if total else 0,
        "baseline_no_memory_equivalent_rate": (
            baseline_no_memory_equiv / dependence_checked
            if dependence_checked
            else None
        ),
        "baseline_non_dependence_rate": (
            baseline_no_memory_equiv / dependence_checked
            if dependence_checked
            else None
        ),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/msu_bench_flat.parquet")
    parser.add_argument("--train-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retriever", choices=["bm25", "hash"], default="bm25")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dependence-check", action="store_true")
    parser.add_argument("--out", default="outputs/deepseek_msu_100_results.json")
    args = parser.parse_args()

    results = run(
        args.parquet,
        args.train_count,
        args.test_count,
        args.out,
        args.top_k,
        args.retriever,
        args.judge,
        args.resume,
        args.dependence_check,
    )
    summary = summarize(results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
