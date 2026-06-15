# Music Memory Evidence Chain Prototype

This is a small, dependency-free prototype for evaluating whether a music
education agent relies on context memory instead of pretrained prior knowledge.

It includes:

- `no_memory`: answers from generic music-prior rules only.
- `raw_context`: scans all provided memories without a structured evidence chain.
- `vanilla_rag`: retrieves top-k memories and answers if possible.
- `memory_chain`: the proposed method. It retrieves required memory types,
  builds an explicit evidence chain, verifies support, and can abstain when
  evidence is insufficient.

Run:

```powershell
python .\run_experiment.py
```

After downloading the MSU-Bench flat parquet from Hugging Face, run a 10-item
smoke test:

```powershell
python .\run_msu_10.py
```

DeepSeek API experiment:

```powershell
$env:DEEPSEEK_API_KEY="..."
python .\run_deepseek_ping.py
python .\run_deepseek_msu_100.py --train-count 100 --test-count 100 --retriever bm25 --judge --resume
```

The toy data is MSU-style: each item contains a score excerpt, music-theory
rules, a question, a gold answer, and gold evidence memory IDs. The intervention
evaluation deletes key memories and checks whether each method changes behavior
or incorrectly keeps answering from prior knowledge.
