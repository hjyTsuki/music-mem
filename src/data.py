import json
from pathlib import Path


def load_benchmark(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_delete_intervention(item):
    deleted = set(item.get("delete_intervention", []))
    changed = dict(item)
    changed["memory_bank"] = [
        memory for memory in item["memory_bank"] if memory["id"] not in deleted
    ]
    changed["intervention"] = {"type": "delete", "deleted": sorted(deleted)}
    return changed
