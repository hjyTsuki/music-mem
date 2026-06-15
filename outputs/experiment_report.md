# MSU-Bench Memory-Grounded Agent Experiment Report

## 1. Experiment Goal

This experiment tests whether an agent can benefit from accumulated task memory in a music score understanding benchmark.

The key research question is:

> Does a standard top-k retrieval baseline actually rely on accumulated memory, or does it mostly answer from the current input and the model's prior knowledge?

We compare a standard BM25 top-k memory retrieval baseline with our memory-grounded evidence-chain pipeline.

## 2. Dataset

Dataset: `Krinos/MSU-Bench`, flat test split.

Local data file:

- `data/msu_bench_flat.parquet`

Split used in this experiment:

- Memory pool: first 100 MSU-Bench examples.
- Test set: next 100 MSU-Bench examples, index 100-199.

Each memory item is built from a previous MSU-Bench QA example:

```json
{
  "id": "mem_0000",
  "song_id": "...",
  "level": 1,
  "question": "...",
  "answer": "...",
  "summary": "Past MSU-Bench example. Level ... Question: ... Answer: ..."
}
```

## 3. Compared Methods

### 3.1 No-Memory Reference

The model receives only:

```text
Current ABC notation + current question
```

This is used as an ablation for measuring whether the baseline actually depends on memory.

### 3.2 Baseline: BM25 Top-k RAG

The baseline retrieves top-k memories with BM25 and directly asks DeepSeek to answer:

```text
BM25 top-k memories + current ABC notation + current question
-> answer
```

This is the standard retrieval-augmented baseline.

### 3.3 Ours: BM25 + Memory Evidence-Chain Pipeline

Our method uses the same BM25 top-k retrieval, but adds an explicit memory-grounding pipeline:

```text
BM25 top-k memories
-> evidence-chain stage
-> answer stage
-> verifier / repair stage
-> final answer
```

The evidence-chain stage must cite memory IDs and describe how retrieved memories provide transferable solving experience.

The answer stage uses:

```text
memory evidence chain + retrieved memories + current ABC notation + question
```

The verifier checks whether the answer directly addresses the question and repairs obvious answer-type errors.

## 4. Evaluation

Model used:

- DeepSeek chat API.

Retriever:

- BM25, `top_k = 5`.

Judge:

- DeepSeek LLM-as-Judge.

For each model answer, the judge receives:

```text
question + gold answer + predicted answer
```

and returns whether the prediction is semantically equivalent to the gold answer.

## 5. Metrics

### Accuracy

- `baseline_accuracy`: LLM-as-Judge accuracy of the BM25 baseline.
- `ours_accuracy`: LLM-as-Judge accuracy of our evidence-chain method.
- `no_memory_accuracy`: LLM-as-Judge accuracy without accumulated memory.

### Memory Usage

- `memory_use_rate`: proportion of examples where the method explicitly cites at least one retrieved memory.
- `avg_retrieved_usage_rate`: average fraction of retrieved top-k memories that are actually cited.
- `citation_precision`: proportion of cited memory IDs that are valid retrieved memory IDs.

### Baseline Memory Dependence

To estimate whether the baseline actually depends on memory, we compare:

```text
baseline answer with BM25 memories
vs.
no-memory answer
```

If DeepSeek Judge says the two answers are semantically equivalent, the baseline is counted as not depending on accumulated memory for that item.

This yields:

- `baseline_non_dependence_rate`
- `baseline_dependent_or_changed_rate`

## 6. Main Results

Source file:

- `outputs/main_experiment_summary.json`

```json
{
  "total": 100,
  "judge_items": 100,
  "dependence_checked_items": 100,
  "baseline_accuracy": 0.4,
  "ours_accuracy": 0.44,
  "no_memory_accuracy": 0.35,
  "baseline_string_accuracy": 0.5,
  "ours_string_accuracy": 0.52,
  "answer_changed_rate": 0.46,
  "ours_exit_rate": 0.0,
  "ours_evidence_sufficient_rate": 1.0,
  "baseline_memory_use_rate": 0.28,
  "ours_memory_use_rate": 1.0,
  "baseline_avg_retrieved_usage_rate": 0.078,
  "ours_avg_retrieved_usage_rate": 0.618,
  "baseline_citation_precision": 0.28,
  "ours_citation_precision": 1.0,
  "baseline_no_memory_equivalent_rate": 0.57,
  "baseline_non_dependence_rate": 0.57
}
```

### Result Table

| Method | Judge Accuracy | String Accuracy | Memory Use Rate | Avg Retrieved Usage | Citation Precision |
|---|---:|---:|---:|---:|---:|
| No Memory | 35% | - | 0% | 0% | - |
| BM25 Top-k Baseline | 40% | 50% | 28% | 7.8% | 28% |
| Ours: Evidence-Chain Pipeline | 44% | 52% | 100% | 61.8% | 100% |

## 7. Baseline Non-Dependence Result

Source file:

- `outputs/baseline_mem_dependence_report.json`

```json
{
  "checked_items": 100,
  "baseline_non_dependent_items": 57,
  "baseline_dependent_or_changed_items": 43,
  "baseline_non_dependence_rate": 0.57,
  "baseline_dependent_or_changed_rate": 0.43,
  "baseline_memory_use_rate_by_citation": 0.28,
  "baseline_avg_retrieved_usage_rate": 0.078,
  "baseline_citation_precision": 0.28
}
```

Interpretation:

In 57% of test cases, the BM25 top-k baseline produced an answer semantically equivalent to its no-memory answer. This suggests that standard top-k retrieval often does not causally change the model's answer, even when retrieved memories are present in the prompt.

## 8. Key Takeaways

1. The BM25 top-k baseline improves over no-memory accuracy:

```text
No memory: 35%
BM25 baseline: 40%
```

2. Our evidence-chain pipeline further improves accuracy:

```text
BM25 baseline: 40%
Ours: 44%
```

3. The baseline frequently fails to explicitly use memory:

```text
Baseline memory use rate: 28%
Ours memory use rate: 100%
```

4. The baseline often behaves like the no-memory setting:

```text
Baseline non-dependence rate: 57%
```

5. Our method makes memory usage explicit and verifiable:

```text
Ours citation precision: 100%
Ours avg retrieved usage rate: 61.8%
```

## 9. Suggested Paper Framing

This preliminary experiment supports the following claim:

> Standard top-k retrieval does not guarantee that an agent faithfully relies on accumulated experience. On MSU-Bench, 57% of BM25 baseline answers are semantically equivalent to no-memory answers. Our evidence-chain pipeline forces the agent to construct memory-grounded reasoning before answering, increasing explicit memory use from 28% to 100% and improving judge accuracy from 40% to 44%.

## 10. Limitations

This is a preliminary experiment, not a final benchmark result.

Important limitations:

- The retriever is BM25, not a neural embedding retriever.
- The accumulated memory is built from previous gold QA examples, not from the agent's own failed attempts and reflections.
- The evaluation subset contains 100 test examples, not the full 1,800-example MSU-Bench.
- The judge is DeepSeek, which is also related to the answering model; future experiments should use a separate judge model or human annotation.
- Memory usage is measured by explicit memory ID citation, so implicit memory influence may be undercounted.

## 11. Output Files

Full result files:

- `outputs/deepseek_msu_100_100_bm25_judge_dep.json`
- `outputs/main_experiment_summary.json`
- `outputs/baseline_mem_dependence_report.json`
- `outputs/baseline_mem_dependence_cases.csv`
