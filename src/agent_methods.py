import json
import re

from src.deepseek_client import chat_completion
from src.retriever import retrieve


def truncate(text, max_chars):
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def parse_json_object(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw": text}


def extract_answer(parsed):
    if isinstance(parsed, dict) and parsed.get("answer") is not None:
        return str(parsed["answer"]).strip()
    raw = str(parsed.get("raw", "")).strip()
    return raw.splitlines()[0].strip() if raw else ""


def format_memories(retrieved):
    if not retrieved:
        return "(no retrieved memories)"

    lines = []
    for item in retrieved:
        memory = item["memory"]
        lines.append(
            f"- memory_id: {memory['id']}\n"
            f"  score: {item['score']:.4f}\n"
            f"  song_id: {memory['song_id']}\n"
            f"  level: {memory['level']}\n"
            f"  past_question: {memory['question']}\n"
            f"  past_answer: {memory['answer']}"
        )
    return "\n".join(lines)


def topk_rag_baseline(row, memories, top_k=5, max_score_chars=12000, retriever="bm25"):
    query = f"{row['song_id']} level {int(row['level'])} {row['question']}"
    retrieved = retrieve(query, memories, top_k=top_k, retriever=retriever)
    prompt = (
        "You answer musical score understanding questions.\n"
        "Use the ABC notation and the retrieved memories if useful.\n"
        "Return compact JSON with keys: answer, evidence.\n\n"
        f"Retrieved memories:\n{format_memories(retrieved)}\n\n"
        f"ABC notation:\n{truncate(row['abc_notation'], max_score_chars)}\n\n"
        f"Question: {row['question']}\n"
    )
    raw = chat_completion(
        [
            {"role": "system", "content": "You are a careful music theory assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=512,
    )
    parsed = parse_json_object(raw)
    return {
        "answer": extract_answer(parsed),
        "raw": raw,
        "parsed": parsed,
        "retrieved": retrieved,
    }


def no_memory_answer(row, max_score_chars=12000):
    prompt = (
        "You answer musical score understanding questions.\n"
        "Use only the current ABC notation. Do not use accumulated memory or "
        "past examples. Return compact JSON with keys: answer, evidence.\n\n"
        f"ABC notation:\n{truncate(row['abc_notation'], max_score_chars)}\n\n"
        f"Question: {row['question']}\n"
    )
    raw = chat_completion(
        [
            {"role": "system", "content": "You are a careful music theory assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=512,
    )
    parsed = parse_json_object(raw)
    return {
        "answer": extract_answer(parsed),
        "raw": raw,
        "parsed": parsed,
        "retrieved": [],
    }


def memory_evidence_chain_pipeline(
    row, memories, top_k=5, max_score_chars=12000, retriever="bm25"
):
    query = f"{row['song_id']} level {int(row['level'])} {row['question']}"
    retrieved = retrieve(query, memories, top_k=top_k, retriever=retriever)

    evidence_prompt = (
        "You are the evidence-chain stage of a memory-grounded music agent.\n"
        "Your task is NOT to answer from general music knowledge.\n"
        "Decide how the retrieved memories can provide transferable experience "
        "for solving the current question type. Memories do not need to contain "
        "the current answer; they may support the answer by providing a prior "
        "solved example, relevant musical feature type, bar-localization pattern, "
        "metadata extraction pattern, or similar level/task category. Build an "
        "evidence chain that cites memory_id values and explains how each memory "
        "guides the current solution process. Prefer status \"sufficient_memory\" "
        "when at least one memory is useful as a strategy. Use "
        "\"insufficient_memory\" only when every retrieved memory is unrelated.\n\n"
        "Return strict JSON with keys:\n"
        "- status: sufficient_memory or insufficient_memory\n"
        "- evidence_chain: list of objects with memory_id, claim, relevance\n"
        "- memory_based_exit_result: one short sentence describing what the "
        "agent is allowed to use from memory as a solving strategy\n\n"
        f"Current song_id: {row['song_id']}\n"
        f"Current level: {int(row['level'])}\n"
        f"Current question: {row['question']}\n\n"
        f"Retrieved memories:\n{format_memories(retrieved)}\n"
    )
    evidence_raw = chat_completion(
        [
            {
                "role": "system",
                "content": "You enforce memory-grounded evidence before answering.",
            },
            {"role": "user", "content": evidence_prompt},
        ],
        temperature=0.0,
        max_tokens=700,
    )
    evidence = parse_json_object(evidence_raw)
    status = str(evidence.get("status", "")).strip().lower()
    exited = status != "sufficient_memory"

    answer_prompt = (
        "You are the answer stage of a memory-grounded music agent.\n"
        "Answer the current question from the ABC notation. Use the memory "
        "evidence chain as a solving strategy: copy its task pattern, cited "
        "feature type, and localization procedure, but do not copy a past answer "
        "unless the current ABC supports it. If the evidence-chain status is "
        "insufficient_memory, still answer from the ABC notation and cite no "
        "memory ids unless one is genuinely useful. Return compact JSON with "
        "keys: answer, evidence, cited_memory_ids.\n\n"
        f"Memory evidence chain:\n{json.dumps(evidence, ensure_ascii=False)}\n\n"
        f"Retrieved memories:\n{format_memories(retrieved)}\n\n"
        f"ABC notation:\n{truncate(row['abc_notation'], max_score_chars)}\n\n"
        f"Question: {row['question']}\n"
    )
    answer_raw = chat_completion(
        [
            {"role": "system", "content": "You are a careful music theory assistant."},
            {"role": "user", "content": answer_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
    )
    parsed = parse_json_object(answer_raw)
    answer = extract_answer(parsed)

    verify_prompt = (
        "You are a verifier for a music score QA answer. Check whether the answer "
        "directly addresses the question and is grounded in the ABC notation. "
        "If the answer is too generic, copied from an unrelated memory, or gives "
        "the wrong type of object, correct it. Return strict JSON with keys: "
        "answer, correction_reason, cited_memory_ids.\n\n"
        f"Question: {row['question']}\n"
        f"Draft answer: {answer}\n"
        f"Memory evidence chain: {json.dumps(evidence, ensure_ascii=False)}\n"
        f"ABC notation:\n{truncate(row['abc_notation'], max_score_chars)}\n"
    )
    verify_raw = chat_completion(
        [
            {"role": "system", "content": "You verify and repair music QA answers."},
            {"role": "user", "content": verify_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
    )
    verify_parsed = parse_json_object(verify_raw)
    final_answer = extract_answer(verify_parsed) or answer
    return {
        "answer": final_answer,
        "raw": answer_raw,
        "parsed": parsed,
        "verify_raw": verify_raw,
        "verify_parsed": verify_parsed,
        "retrieved": retrieved,
        "evidence_raw": evidence_raw,
        "evidence": evidence,
        "exited": exited,
    }
