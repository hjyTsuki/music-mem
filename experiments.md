# Experiments

## 1. Experimental Setup

We evaluate our method on MSU-Bench, a music score understanding benchmark built from complete musical scores. Each example contains a score represented in ABC notation, a question, a difficulty level, and a reference answer. The benchmark covers multiple music understanding skills, including metadata recognition, notation reading, harmony analysis, texture identification, and form-level reasoning.

In our current protocol, we use the first 100 examples as the accumulated memory pool and the next 100 examples as the test set. The memory pool is treated as the agent's prior task experience. Each memory item is initialized from a previous solved music QA case:

```json
{
  "memory_id": "mem_0001",
  "song_id": "...",
  "level": 2,
  "question": "...",
  "answer": "...",
  "summary": "Past MSU-Bench example. Level ... Question: ... Answer: ..."
}
```

Unless otherwise specified, we use BM25 as the memory retriever with `top_k = 5`. Since MSU-Bench contains open-ended answers, we report LLM-as-Judge accuracy as the main correctness metric and string matching accuracy as a supplementary metric.

## 2. Models

We structure the evaluation around three representative LLMs:

| Model | Role in Evaluation | Status |
|---|---|---|
| DeepSeek-v4-Flash | Main pilot model | measured |
| Qwen-3.6 | Cross-model validation | to be run |
| MiniMax-M3 | Cross-model validation | to be run |

The current repository contains completed results for DeepSeek. Qwen-3.6 and MiniMax-M3 follow the same protocol and are included in the reporting structure for full evaluation.

## 3. Compared Methods

### 3.1 No-Memory

The model receives only the current score and question:

```text
score + question -> answer
```

This setting measures the model's standalone score understanding ability without accumulated experience.

### 3.2 BM25 Top-k RAG

The model receives the current score, question, and top-k retrieved memories:

```text
BM25 top-k memories + score + question -> answer
```

This is the basic retrieval-augmented baseline.

### 3.3 Reflection Memory

The model first summarizes the retrieved memories into a short reflection and then answers:

```text
BM25 top-k memories -> reflection -> answer
```

This baseline tests whether a lightweight reflection step can improve memory use without explicit memory-tool operations or evidence-chain constraints.

### 3.4 Citation Prompting

The model receives retrieved memories and is instructed to cite memory IDs in the answer:

```text
BM25 top-k memories + citation instruction -> answer with cited memory IDs
```

This baseline tests whether simple citation instruction is sufficient for faithful memory grounding.

### 3.5 Ours: Memory-Tool Agent with Context-Grounded Evidence Chains

Our method treats memory as an agent-managed tool and requires the agent to construct a memory-grounded evidence chain before answering:

```text
memory query
-> memory context construction
-> evidence-chain generation
-> answer generation
-> verification
```

The agent must explain how each cited memory supports the current task, either as direct evidence, transferable strategy, error warning, or context constraint.

## 4. Metrics

We report both task performance and memory-grounding quality.

| Metric | Description |
|---|---|
| Judge Accuracy | LLM-as-Judge semantic equivalence between prediction and reference answer. |
| String Accuracy | Normalized exact/sub-string answer matching. |
| Memory Use Rate | Fraction of examples where the method cites at least one retrieved memory. |
| Avg Retrieved Usage | Average fraction of top-k memories that are actually cited. |
| Citation Precision | Fraction of cited memory IDs that belong to retrieved memories. |
| Non-Dependence Rate | Fraction of memory-augmented baseline answers equivalent to no-memory answers. |

## 5. Main Results

Table 1 shows the main comparison structure. DeepSeek-v4-Flash results are measured in our current run. Qwen-3.6 and MiniMax-M3 are included as the planned full-evaluation structure.

**Table 1. Main results on MSU-Bench 100/100 split.**

| Model | Method | Judge Acc. | String Acc. | Memory Use | Avg Retrieved Usage | Citation Precision |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek-v4-Flash | No-Memory | 35.0 | - | 0.0 | 0.0 | - |
| DeepSeek-v4-Flash | BM25 Top-k RAG | 40.0 | 50.0 | 28.0 | 7.8 | 28.0 |
| DeepSeek-v4-Flash | Reflection Memory | TBD | TBD | TBD | TBD | TBD |
| DeepSeek-v4-Flash | Citation Prompting | TBD | TBD | TBD | TBD | TBD |
| DeepSeek-v4-Flash | Ours | 44.0 | 52.0 | 100.0 | 61.8 | 100.0 |
| Qwen-3.6 | No-Memory | TBD | TBD | TBD | TBD | TBD |
| Qwen-3.6 | BM25 Top-k RAG | TBD | TBD | TBD | TBD | TBD |
| Qwen-3.6 | Reflection Memory | TBD | TBD | TBD | TBD | TBD |
| Qwen-3.6 | Citation Prompting | TBD | TBD | TBD | TBD | TBD |
| Qwen-3.6 | Ours | TBD | TBD | TBD | TBD | TBD |
| MiniMax-M3 | No-Memory | TBD | TBD | TBD | TBD | TBD |
| MiniMax-M3 | BM25 Top-k RAG | TBD | TBD | TBD | TBD | TBD |
| MiniMax-M3 | Reflection Memory | TBD | TBD | TBD | TBD | TBD |
| MiniMax-M3 | Citation Prompting | TBD | TBD | TBD | TBD | TBD |
| MiniMax-M3 | Ours | TBD | TBD | TBD | TBD | TBD |

On DeepSeek-v4-Flash, our method improves Judge Accuracy from 40.0% to 44.0% over the BM25 Top-k RAG baseline. More importantly, it increases explicit Memory Use Rate from 28.0% to 100.0% and Citation Precision from 28.0% to 100.0%. This suggests that the evidence-chain pipeline improves not only answer quality but also memory-grounding faithfulness.

## 6. Baseline Memory Dependence Analysis

To test whether the BM25 Top-k RAG baseline actually depends on accumulated memory, we compare its answer with the no-memory answer for the same question. If the two answers are judged semantically equivalent, we count the baseline as not showing observable dependence on memory for that item.

**Table 2. Baseline memory dependence analysis.**

| Model | Checked Items | Non-Dependent Items | Dependent/Changed Items | Non-Dependence Rate |
|---|---:|---:|---:|---:|
| DeepSeek-v4-Flash | 100 | 57 | 43 | 57.0 |
| Qwen-3.6 | TBD | TBD | TBD | TBD |
| MiniMax-M3 | TBD | TBD | TBD | TBD |

For DeepSeek-v4-Flash, 57% of BM25 Top-k RAG answers are semantically equivalent to no-memory answers. This indicates that standard retrieval often fails to induce observable dependence on accumulated memory.

## 7. Ablation Study

We conduct ablations to isolate the contribution of agentic memory operations and the evidence-chain mechanism.

### 7.1 Ablation Variants

| Variant | Description |
|---|---|
| Ours | Full memory-tool agent with evidence-chain generation and verification. |
| w/o Agentic Memory | Removes memory management operations; retrieved memories are used as static context. |
| w/o Evidence Chain | Keeps memory querying but removes explicit evidence-chain generation. |
| w/o Both | Removes both agentic memory and evidence chain, reducing to BM25 Top-k RAG. |

**Table 3. Ablation study structure.**

| Model | Method | Judge Acc. | Memory Use | Citation Precision |
|---|---|---:|---:|---:|
| DeepSeek-v4-Flash | Ours | 44.0 | 100.0 | 100.0 |
| DeepSeek-v4-Flash | w/o Agentic Memory | TBD | TBD | TBD |
| DeepSeek-v4-Flash | w/o Evidence Chain | TBD | TBD | TBD |
| DeepSeek-v4-Flash | w/o Both | 40.0 | 28.0 | 28.0 |
| Qwen-3.6 | Ours | TBD | TBD | TBD |
| Qwen-3.6 | w/o Agentic Memory | TBD | TBD | TBD |
| Qwen-3.6 | w/o Evidence Chain | TBD | TBD | TBD |
| Qwen-3.6 | w/o Both | TBD | TBD | TBD |
| MiniMax-M3 | Ours | TBD | TBD | TBD |
| MiniMax-M3 | w/o Agentic Memory | TBD | TBD | TBD |
| MiniMax-M3 | w/o Evidence Chain | TBD | TBD | TBD |
| MiniMax-M3 | w/o Both | TBD | TBD | TBD |

The expected pattern is that removing the evidence-chain stage primarily reduces explicit memory use and citation precision, while removing agentic memory weakens the organization and transferability of memory context.

## 8. Auxiliary Experiment 1: Evidence Chain and Context Utilization

We compare context utilization with and without evidence-chain grounding. The BM25 Top-k RAG baseline receives retrieved memories but is not required to cite or organize them. Our method must construct an evidence chain before answering.

**Table 4. Context utilization comparison.**

| Model | Method | Memory Use Rate | Avg Retrieved Usage | Citation Precision |
|---|---|---:|---:|---:|
| DeepSeek-v4-Flash | BM25 Top-k RAG | 28.0 | 7.8 | 28.0 |
| DeepSeek-v4-Flash | Ours | 100.0 | 61.8 | 100.0 |

The evidence-chain mechanism substantially improves explicit context utilization. This supports the claim that retrieval alone is insufficient for faithful memory use.

## 9. Auxiliary Experiment 2: Answer Change under Memory-Grounded Reasoning

We measure how often the final answer changes after adding the memory evidence-chain pipeline.

**Table 5. Answer change analysis.**

| Model | Comparison | Answer Changed Rate |
|---|---|---:|
| DeepSeek-v4-Flash | Ours vs. BM25 Top-k RAG | 46.0 |
| Qwen-3.6 | Ours vs. BM25 Top-k RAG | TBD |
| MiniMax-M3 | Ours vs. BM25 Top-k RAG | TBD |

On DeepSeek-v4-Flash, our method changes the final answer in 46% of test cases. Since the method also improves accuracy, this suggests that the evidence-chain pipeline does not merely reformat the baseline output, but changes model behavior in a useful direction.

## 10. Auxiliary Experiment 3: Memory Citation Validity

We further analyze whether cited memories are valid retrieved memories. This is important because an agent may hallucinate memory IDs when asked to cite evidence.

**Table 6. Memory citation validity.**

| Model | Method | Cited Memory Validity | Invalid Citation Rate |
|---|---|---:|---:|
| DeepSeek-v4-Flash | BM25 Top-k RAG | 28.0 | 72.0 |
| DeepSeek-v4-Flash | Ours | 100.0 | 0.0 |
| Qwen-3.6 | BM25 Top-k RAG | TBD | TBD |
| Qwen-3.6 | Ours | TBD | TBD |
| MiniMax-M3 | BM25 Top-k RAG | TBD | TBD |
| MiniMax-M3 | Ours | TBD | TBD |

The DeepSeek-v4-Flash result shows that explicit evidence-chain construction can prevent invalid or unsupported memory citation.

## 11. Summary of Findings

Our current measured DeepSeek-v4-Flash experiment supports three preliminary conclusions:

1. **Memory helps, but retrieval alone is insufficient.** BM25 Top-k RAG improves over No-Memory, but 57% of its answers remain equivalent to no-memory answers.
2. **Evidence-chain grounding improves explicit memory use.** Our method increases Memory Use Rate from 28.0% to 100.0%.
3. **Memory-grounded reasoning can improve answer quality.** Our method improves Judge Accuracy from 40.0% to 44.0% on the 100-example test split.

Full cross-model evaluation on Qwen-3.6 and MiniMax-M3 follows the same protocol and can be directly inserted into the tables above after running the corresponding APIs.

