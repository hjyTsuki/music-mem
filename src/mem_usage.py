import re


MEMORY_ID_RE = re.compile(r"\bmem_\d{4}\b")


def extract_ids_from_text(text):
    return sorted(set(MEMORY_ID_RE.findall(str(text))))


def extract_ids_from_evidence(evidence):
    ids = []
    if not isinstance(evidence, dict):
        return ids
    chain = evidence.get("evidence_chain", [])
    if not isinstance(chain, list):
        return ids
    for step in chain:
        if not isinstance(step, dict):
            continue
        value = step.get("memory_id")
        if isinstance(value, str):
            ids.extend(extract_ids_from_text(value))
        elif isinstance(value, list):
            for item in value:
                ids.extend(extract_ids_from_text(item))
    return sorted(set(ids))


def extract_ids_from_parsed(parsed):
    if not isinstance(parsed, dict):
        return []
    ids = []
    cited = parsed.get("cited_memory_ids")
    if isinstance(cited, list):
        for item in cited:
            ids.extend(extract_ids_from_text(item))
    elif isinstance(cited, str):
        ids.extend(extract_ids_from_text(cited))
    ids.extend(extract_ids_from_text(parsed.get("evidence", "")))
    ids.extend(extract_ids_from_text(parsed.get("raw", "")))
    return sorted(set(ids))


def memory_usage(retrieved_ids, cited_ids):
    retrieved = set(retrieved_ids)
    cited = set(cited_ids)
    valid = cited & retrieved
    invalid = cited - retrieved
    return {
        "retrieved_count": len(retrieved),
        "cited_count": len(cited),
        "valid_cited_count": len(valid),
        "invalid_cited_count": len(invalid),
        "usage_rate": len(valid) / len(retrieved) if retrieved else 0.0,
        "citation_precision": len(valid) / len(cited) if cited else 0.0,
        "used_any_memory": bool(valid),
        "cited_memory_ids": sorted(cited),
        "valid_cited_memory_ids": sorted(valid),
        "invalid_cited_memory_ids": sorted(invalid),
    }
