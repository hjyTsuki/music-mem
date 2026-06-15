from pathlib import Path
import sys

from src.convert_msu import convert_msu_flat
from src.data import load_benchmark
from src.eval import evaluate_method, summarize
from src.methods import METHODS


def pct(value):
    return f"{value * 100:5.1f}%"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).parent
    parquet_path = root / "data" / "msu_bench_flat.parquet"
    converted_path = root / "data" / "msu_bench_10_membench.json"

    if not parquet_path.exists():
        raise SystemExit(
            "Missing data/msu_bench_flat.parquet. Download the Hugging Face "
            "flat parquet before running this script."
        )

    convert_msu_flat(parquet_path, converted_path, limit=10)
    items = load_benchmark(converted_path)

    print("MSU-Bench 10-item smoke test")
    print(f"Converted: {converted_path}")
    print(f"Items: {len(items)}")
    print()
    print(
        "method         accuracy  evidence_f1  delete_faith  prior_leak  del_abstain"
    )
    print("-" * 76)

    all_rows = {}
    for name, method in METHODS.items():
        rows = evaluate_method(items, method)
        all_rows[name] = rows
        summary = summarize(rows)
        print(
            f"{name:14}"
            f"{pct(summary['accuracy']):>10}"
            f"{pct(summary['evidence_f1']):>13}"
            f"{pct(summary['delete_faithfulness']):>14}"
            f"{pct(summary['prior_leak_rate']):>12}"
            f"{pct(summary['delete_abstain_rate']):>13}"
        )

    print()
    print("First 10 MSU-Bench questions")
    print("-" * 76)
    for item, row in zip(items, all_rows["memory_chain"]):
        print(
            f"{item['id']} | level={item['level']} | q={item['question']} | "
            f"gold={item['answer']} | pred={row['answer']} | "
            f"after_delete={row['delete_answer']}"
        )


if __name__ == "__main__":
    main()
