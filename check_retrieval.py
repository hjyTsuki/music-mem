import sys

import pandas as pd

from run_deepseek_msu_100 import build_memory
from src.retriever import retrieve


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    df = pd.read_parquet("data/msu_bench_flat.parquet")
    memories = [build_memory(row, idx) for idx, row in df.head(100).iterrows()]
    row = df.iloc[100]
    query = f"{row['song_id']} level {int(row['level'])} {row['question']}"
    hits = retrieve(query, memories, top_k=5, retriever="bm25")

    print("Query:", query)
    print("Top BM25 hits:")
    for hit in hits:
        memory = hit["memory"]
        print(
            f"{hit['score']:.4f} | {memory['id']} | level={memory['level']} | "
            f"q={memory['question']} | a={memory['answer']}"
        )


if __name__ == "__main__":
    main()
