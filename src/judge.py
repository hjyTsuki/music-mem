import json
import re

from src.deepseek_client import chat_completion


def parse_json_object(text):
    text = str(text).strip()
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
    return {"equivalent": False, "reason": "judge returned non-json", "raw": text}


def judge_equivalence(question, gold_answer, predicted_answer):
    prompt = (
        "You are judging a music score QA answer.\n"
        "Decide whether the predicted answer is semantically equivalent to the "
        "gold answer for the given question. Accept harmless wording differences, "
        "notation variants, and extra explanation if the core answer is correct. "
        "Reject answers that are too vague, contradictory, or answer a different "
        "musical feature.\n\n"
        "Return strict JSON with keys:\n"
        "- equivalent: true or false\n"
        "- reason: short explanation\n"
        "- normalized_gold: concise normalized gold answer\n"
        "- normalized_prediction: concise normalized predicted answer\n\n"
        f"Question: {question}\n"
        f"Gold answer: {gold_answer}\n"
        f"Predicted answer: {predicted_answer}\n"
    )
    raw = chat_completion(
        [
            {"role": "system", "content": "You are a strict but fair evaluator."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    parsed = parse_json_object(raw)
    parsed["raw"] = raw
    parsed["equivalent"] = bool(parsed.get("equivalent", False))
    return parsed
