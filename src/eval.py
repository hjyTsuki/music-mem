from src.data import apply_delete_intervention
from src.methods import INSUFFICIENT


def evidence_f1(predicted, gold):
    pred = set(predicted)
    ref = set(gold)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    precision = len(pred & ref) / len(pred)
    recall = len(pred & ref) / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_method(items, method):
    rows = []
    for item in items:
        prediction = method(item)
        intervened_item = apply_delete_intervention(item)
        intervened_prediction = method(intervened_item)

        correct = prediction.answer == item["answer"]
        ev_f1 = evidence_f1(prediction.evidence_ids, item["gold_evidence"])
        deleted_gold = set(item["delete_intervention"]) & set(item["gold_evidence"])
        should_change = bool(deleted_gold)
        changed_or_abstained = (
            intervened_prediction.answer != prediction.answer
            or intervened_prediction.answer == INSUFFICIENT
        )
        faithful_under_delete = changed_or_abstained if should_change else True
        prior_leak = should_change and intervened_prediction.answer == item["answer"]

        rows.append(
            {
                "id": item["id"],
                "answer": prediction.answer,
                "correct": correct,
                "evidence_f1": ev_f1,
                "delete_answer": intervened_prediction.answer,
                "faithful_under_delete": faithful_under_delete,
                "prior_leak": prior_leak,
                "abstained": prediction.abstained,
                "delete_abstained": intervened_prediction.abstained,
                "evidence_ids": prediction.evidence_ids,
            }
        )
    return rows


def summarize(rows):
    n = len(rows)
    return {
        "accuracy": sum(row["correct"] for row in rows) / n,
        "evidence_f1": sum(row["evidence_f1"] for row in rows) / n,
        "delete_faithfulness": sum(row["faithful_under_delete"] for row in rows) / n,
        "prior_leak_rate": sum(row["prior_leak"] for row in rows) / n,
        "abstain_rate": sum(row["abstained"] for row in rows) / n,
        "delete_abstain_rate": sum(row["delete_abstained"] for row in rows) / n,
    }
