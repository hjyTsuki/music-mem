# Method

## Overview

We propose a **Memory-Tool Agent with Context-Grounded Evidence Chains** for music education and music score understanding. The central idea is to treat memory not as a passive retrieval database, but as an agent-managed tool. The agent can actively query, add, update, and remove memory, and it must construct an explicit evidence chain over memory context before producing an answer.

Given a music score, a question, and an accumulated memory store, the agent follows the pipeline below:

```text
Task analysis
-> memory tool planning
-> memory query
-> memory context construction
-> evidence-chain generation
-> answer generation
-> verification
-> memory update
```

The pipeline is designed for music education settings, where an agent should not only answer the current question but also reuse prior solved cases, avoid repeated mistakes, and gradually build reusable music reasoning strategies.

## Problem Formulation

Let a task instance be:

```text
x = (s, q)
```

where `s` is the current music score representation, such as ABC notation or score image, and `q` is the current music understanding question. The agent maintains a memory store:

```text
M = {m_1, m_2, ..., m_n}
```

Each memory item records previous task experience, score facts, error cases, strategies, or learner-specific information. The goal is to generate an answer:

```text
y = Agent(s, q, M)
```

such that the answer is not only correct, but also grounded in an explicit memory context. In particular, the agent must produce an intermediate evidence chain:

```text
c = EvidenceChain(q, M_q)
```

where `M_q` is the set of memories retrieved or selected for the current task. The final answer is generated conditioned on both the score and the evidence chain:

```text
y = GenerateAnswer(s, q, c, M_q)
```

This formulation separates memory retrieval from memory use. A memory is considered used only if it appears in the evidence chain or is explicitly cited in the final answer.

## Agentic Memory Tool

The agent is equipped with a memory tool that supports four core operations:

```python
memory.add(item)
memory.query(query, top_k)
memory.update(memory_id, new_content)
memory.remove(memory_id, reason)
```

These operations allow the agent to maintain its own experience over time.

### Add

The agent adds a memory when a task produces reusable information, such as a solved case, a discovered strategy, or an error correction.

Example:

```json
{
  "action": "add",
  "type": "strategy",
  "content": "For bar-localized clef questions, inspect local clef changes near the target bar instead of relying on the global score header.",
  "source_question": "In bar 20, what is the new clef?",
  "source_answer": "Treble clef"
}
```

### Query

Before answering, the agent queries memory according to the current task type.

Example:

```json
{
  "action": "query",
  "query": "bar-localized clef change question",
  "target_types": ["strategy", "solved_case", "error_case"],
  "top_k": 5
}
```

### Update

The agent updates memory when later evidence refines a previous experience.

Example:

```json
{
  "action": "update",
  "memory_id": "mem_0041",
  "new_content": "Clef-change questions require checking both explicit clef tokens and local key/voice context in ABC notation."
}
```

### Remove

The agent removes memory when it is outdated, misleading, or repeatedly causes incorrect transfer.

Example:

```json
{
  "action": "remove",
  "memory_id": "mem_0032",
  "reason": "This memory incorrectly transfers a tempo-marking strategy to clef identification tasks."
}
```

## Memory Schema

Each memory item is represented as a structured object:

```json
{
  "memory_id": "mem_0042",
  "type": "solved_case",
  "source": "MSU-Bench",
  "task_level": 2,
  "music_feature": "accidental",
  "content": "A solved bar-level accidental identification example.",
  "evidence": {
    "question": "In bar 52, is there an accidental?",
    "answer": "Yes, E natural",
    "score_span": "bar 52"
  },
  "confidence": 0.86,
  "usage_count": 3,
  "status": "active"
}
```

We use five main memory types.

| Type | Description |
|---|---|
| `solved_case` | A previous successfully solved music QA case. |
| `error_case` | A previous failure and its correction. |
| `strategy` | A reusable music reasoning or teaching strategy. |
| `score_fact` | A local or global fact extracted from a score. |
| `student_state` | Learner-specific information such as misconceptions or progress. |

In the current implementation, memory is initialized from previous MSU-Bench QA examples. In a full agent setting, memory can be continuously expanded through interaction, reflection, and verification.

## Task Analysis and Memory Planning

Given a question, the agent first identifies the required music reasoning type. For example:

| Question Type | Required Memory |
|---|---|
| Metadata question | solved metadata cases, score header strategies |
| Bar-localized notation question | local notation strategies, solved bar-level cases |
| Harmony question | chord analysis strategies, prior harmony cases |
| Texture/form question | texture classification strategies, form analysis cases |
| Student tutoring question | student state, error cases, teaching feedback |

The agent then creates a memory query plan:

```json
{
  "task_type": "bar_localized_notation",
  "required_memory_types": ["strategy", "solved_case", "error_case"],
  "query": "bar-level accidental identification in ABC notation",
  "top_k": 5
}
```

The memory tool returns a set of candidate memories:

```text
M_q = memory.query(query, top_k)
```

## Memory Context Construction

Retrieved memories are organized into a structured memory context. Each memory receives a role that describes how it should be used.

```json
{
  "memory_context": [
    {
      "memory_id": "mem_0052",
      "role": "strategy",
      "claim": "Bar-localized notation questions require checking the target bar directly."
    },
    {
      "memory_id": "mem_0087",
      "role": "error_warning",
      "claim": "Do not infer accidentals from the global key alone; inspect explicit symbols in the target bar."
    }
  ]
}
```

The role can be one of:

| Role | Meaning |
|---|---|
| `direct_evidence` | The memory directly supports a claim. |
| `strategy` | The memory provides a transferable solving procedure. |
| `error_warning` | The memory warns against a previous mistake. |
| `context_constraint` | The memory restricts the valid answer space. |
| `student_context` | The memory provides learner-specific context. |

## Context-Grounded Evidence Chain

Before answering, the agent must generate an evidence chain over the memory context. The evidence chain specifies how retrieved memories are used.

```json
{
  "memory_sufficiency": "sufficient",
  "evidence_chain": [
    {
      "step": 1,
      "memory_id": "mem_0052",
      "use_type": "strategy",
      "claim": "The current question is bar-localized, so inspect symbols in the target bar."
    },
    {
      "step": 2,
      "memory_id": "mem_0087",
      "use_type": "error_warning",
      "claim": "Avoid answering from global key signature alone."
    }
  ],
  "allowed_answer_scope": "The answer must be grounded in the current target bar and may use memory only as solving guidance."
}
```

This step is the core of our method. It prevents the agent from treating memory as unstructured prompt text. Instead, the agent must explicitly state:

1. which memories are useful;
2. what role each memory plays;
3. how the memory constrains or guides the current answer;
4. whether memory is sufficient for the current task.

## Answer Generation

After constructing the evidence chain, the agent generates the final answer conditioned on:

```text
current score
current question
retrieved memory context
memory evidence chain
```

The output format is:

```json
{
  "answer": "Treble clef",
  "score_evidence": "The ABC notation switches to treble clef near the target bar.",
  "memory_evidence": [
    {
      "memory_id": "mem_0041",
      "role": "strategy",
      "used_for": "checking local clef changes"
    }
  ],
  "cited_memory_ids": ["mem_0041"]
}
```

The answer is allowed to use memory in different ways. A memory may provide a direct answer, but more often it provides a reusable strategy or an error warning. This is important for music education because past experience often helps by guiding how to solve a new problem rather than by containing the new answer directly.

## Verification

The verifier checks whether the answer is valid under the memory-grounded constraints.

It verifies:

1. whether cited memory IDs exist in the retrieved memory set;
2. whether the answer directly addresses the question;
3. whether the answer is supported by the current score;
4. whether the answer incorrectly copies a past memory answer;
5. whether the cited memories support the stated evidence-chain roles.

If the answer fails verification, the verifier can repair the answer or mark the memory grounding as insufficient.

Example verification output:

```json
{
  "verdict": "repair",
  "issue": "The draft answer copied a past tempo answer instead of reading the current score.",
  "repaired_answer": "Andante",
  "valid_cited_memory_ids": ["mem_0003"]
}
```

## Memory Update

After the task is completed, the agent updates memory. The update depends on the result.

If the answer is correct, the agent may add a solved case:

```json
{
  "type": "solved_case",
  "content": "Solved a clef-change question by inspecting local ABC clef markers near the target bar.",
  "source_question": "In bar 20, what is the new clef?",
  "source_answer": "Treble clef"
}
```

If the answer is incorrect, the agent may add an error case:

```json
{
  "type": "error_case",
  "content": "The agent incorrectly answered a tempo question with a numeric metronome marking when the gold answer expected a descriptive tempo marking.",
  "correction": "Distinguish descriptive tempo text from metronome markings."
}
```

If several related memories are accumulated, the agent may compress them into a strategy:

```json
{
  "type": "strategy",
  "content": "For tempo-marking questions, first search for descriptive text such as Andante or Allegro before using numeric Q: markings."
}
```

This update mechanism enables the agent to gradually transform individual experiences into reusable procedural memory.

## Inference Modes

We define two inference modes.

### Strict Memory-Grounded Mode

In strict mode, the agent abstains when memory is insufficient:

```text
memory insufficient -> abstain
```

This mode is useful for measuring memory faithfulness because the agent cannot answer without memory support.

### Practical Music QA Mode

In practical mode, the agent can still answer from the current score when memory is insufficient, but it must mark low memory dependence:

```text
memory insufficient -> answer from score with low memory dependence
```

This mode is useful for task performance because it avoids unnecessary abstention while still reporting memory usage explicitly.

## Metrics Supported by the Method

The method naturally supports several evaluation metrics:

| Metric | Description |
|---|---|
| Answer accuracy | Whether the final answer is correct. |
| Memory use rate | Fraction of examples citing at least one retrieved memory. |
| Average retrieved usage | Fraction of top-k memories actually used. |
| Citation precision | Fraction of cited memories that are valid retrieved memories. |
| Evidence-chain sufficiency | Fraction of examples where memory context is judged sufficient. |
| Non-dependence rate | Fraction of memory-augmented answers equivalent to no-memory answers. |

These metrics evaluate not only whether the agent answers correctly, but also whether it uses memory in an explicit and verifiable way.

