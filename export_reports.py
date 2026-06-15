import argparse
import csv
import json
from pathlib import Path

from run_deepseek_msu_100 import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--main-summary", required=True)
    parser.add_argument("--dependence-report", required=True)
    parser.add_argument("--dependence-csv", required=True)
    args = parser.parse_args()

    with Path(args.results).open("r", encoding="utf-8") as f:
        data = json.load(f)

    summary = summarize(data)
    Path(args.main_summary).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.main_summary).open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    checked = [
        item
        for item in data
        if item.get("baseline_no_memory_equivalent") is not None
    ]
    non_dependent = [
        item for item in checked if item.get("baseline_no_memory_equivalent") is True
    ]
    dependent = [
        item for item in checked if item.get("baseline_no_memory_equivalent") is False
    ]
    report = {
        "definition": (
            "baseline_non_dependence means the BM25 top-k baseline answer is "
            "judged semantically equivalent to the no-memory answer for the same "
            "question, suggesting the retrieved accumulated memories did not "
            "causally change the answer."
        ),
        "checked_items": len(checked),
        "baseline_non_dependent_items": len(non_dependent),
        "baseline_dependent_or_changed_items": len(dependent),
        "baseline_non_dependence_rate": (
            len(non_dependent) / len(checked) if checked else None
        ),
        "baseline_dependent_or_changed_rate": (
            len(dependent) / len(checked) if checked else None
        ),
        "baseline_memory_use_rate_by_citation": summary.get("baseline_memory_use_rate"),
        "baseline_avg_retrieved_usage_rate": summary.get(
            "baseline_avg_retrieved_usage_rate"
        ),
        "baseline_citation_precision": summary.get("baseline_citation_precision"),
    }
    with Path(args.dependence_report).open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with Path(args.dependence_csv).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "level",
                "question",
                "gold",
                "baseline_answer",
                "no_memory_answer",
                "baseline_no_memory_equivalent",
                "baseline_correct",
                "no_memory_correct",
                "baseline_retrieved_memory_ids",
            ],
        )
        writer.writeheader()
        for item in checked:
            writer.writerow(
                {
                    "index": item["index"],
                    "level": item["level"],
                    "question": item["question"],
                    "gold": item["gold"],
                    "baseline_answer": item["baseline_answer"],
                    "no_memory_answer": item.get("no_memory_answer"),
                    "baseline_no_memory_equivalent": item.get(
                        "baseline_no_memory_equivalent"
                    ),
                    "baseline_correct": item.get("baseline_correct"),
                    "no_memory_correct": item.get("no_memory_correct"),
                    "baseline_retrieved_memory_ids": " ".join(
                        item.get("baseline_retrieved_memory_ids", [])
                    ),
                }
            )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
