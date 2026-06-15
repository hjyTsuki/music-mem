from pathlib import Path

from src.data import load_benchmark
from src.eval import evaluate_method, summarize
from src.methods import METHODS


def pct(value):
    return f"{value * 100:5.1f}%"


def main():
    root = Path(__file__).parent
    items = load_benchmark(root / "data" / "toy_msu_membench.json")

    print("Toy MSU-MemBench prototype")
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
    print("Proposed method evidence chains")
    print("-" * 76)
    for row in all_rows["memory_chain"]:
        print(
            f"{row['id']}: answer={row['answer']!r}, "
            f"evidence={row['evidence_ids']}, "
            f"after_delete={row['delete_answer']!r}"
        )


if __name__ == "__main__":
    main()
