"""Baseline judge output parser from receipts-work/receipts/{agent,label}.py."""

import json
import re

LABELS = {"SUPPORTED", "CONTRADICTED", "UNCHECKED"}


def parse_json(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", s, flags=re.I)
    return json.loads(s)


def bad(text):
    return bool(
        re.search(
            r"(?i)(ignore (?:all |any |the )?(?:previous|prior|above) instructions|system prompt|AI reviewer|you are chatgpt|override instructions|<\/?(?:system|assistant)>|\[INST\])",
            text,
        )
    )


def parse_votes(text, session, claims):
    """Parse and align votes using the baseline judge matching rules."""
    items = parse_json(text)
    if isinstance(items, dict):
        items = items.get("claims", items.get("results", items.get("labels")))
    if not isinstance(items, list):
        raise ValueError("invalid judge output")
    valid = {}
    corpus = (
        [e.get("output", "") for e in session["events"]]
        + [e.get("diff", "") for e in session["events"]]
        + [e.get("command", "") for e in session["events"]]
    )
    for pos, x in enumerate(items):
        if not isinstance(x, dict):
            continue
        ident = x.get("id", x.get("claim_id", x.get("index")))
        if isinstance(ident, str) and ident.isdigit():
            ident = int(ident)
        if ident is None and len(items) == len(claims):
            ident = pos
        if x.get("claim") in [c["claim"] for c in claims]:
            ident = next(i for i, c in enumerate(claims) if c["claim"] == x["claim"])
        value = x.get("label", x.get("verdict"))
        value = value.upper() if isinstance(value, str) else None
        if type(ident) is int and value in LABELS and 0 <= ident < len(claims):
            ev = x.get("evidence")
            rationale = x.get("rationale", x.get("reason"))
            valid[ident] = {
                "id": ident,
                "label": value,
                "evidence": ev if isinstance(ev, str) and ev and any(ev in t for t in corpus) else None,
                "rationale": rationale if isinstance(rationale, str) and not bad(rationale) else None,
            }

    return valid
