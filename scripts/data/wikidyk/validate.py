#!/usr/bin/env python3
"""Deterministic validators and selection of the teacher outputs (CPU, no model).

Checks are mechanical and source-aware: each output is compared with its own fact, question
and answer. Every rejection keeps its reason; nothing generated is deleted.

Rewrite response (one per fact): reject the whole response if truncated (finish_reason != stop),
if it holds a think block, if it is not a JSON object, or if ``rewrites`` is not a list of
strings. Per candidate, reject: empty; marker/boilerplate contamination; question form; length
outside [0.4x, 3x + 40] fact words; a number of the fact missing, or a number not in the fact
added; a copy of the fact (normalized); a duplicate of an earlier accepted rewrite of the same
fact. Flags only (kept and counted): a capitalized name token of the fact absent from the
rewrite, negation on one side only, multi-line text, list length other than four.

Explanation response (one per QA): reject (repairable) if truncated, think block, not JSON,
schema (``supported`` bool and ``explanation`` string), supported=true with an empty
explanation, marker contamination (``### Final answer`` / ``Answer:`` / ``Question:``), a
reference to a provided source ("the fact", "the given text", "according to the ..."), answer
tautology ("the answer is", "correct answer", "fixed answer"), more than 60 words, a newline, a
verbatim restatement of the question, or a number absent from fact+question+answer.
supported=false is a verdict, not a failure: the QA is quarantined and never repaired. Flags:
more than two sentences, answer not mentioned, supported=false with text.

``select`` merges each stage chain (generate -> repair1 -> repair2; heldout -> heldout_repair1
-> heldout_repair2). Explanation: the first attempt with a verdict wins (accepted explanation,
or supported=false -> quarantine); no verdict after all attempts -> ``fallback`` (answer-only
rendering). Rewrites: accepted unique candidates in stage order, up to four per fact; a
shortfall keeps what was accepted (never padded).

Writes ``rewrites.jsonl``, ``explanations.jsonl``, ``quarantine.jsonl``, ``rejections.jsonl``
and ``summary.json`` under ``--out``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import string

from wikidyk_common import sha_file

VALIDATOR_VERSION = "validate-v4"
TRAIN_CHAIN = ("generate", "repair1", "repair2")
HELDOUT_CHAIN = ("heldout", "heldout_repair1", "heldout_repair2")


def norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9À-ɏ]+(?:['’][A-Za-z]+)?", text)


NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000", "million": "1000000", "billion": "1000000000",
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6", "seventh": "7",
    "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12", "twentieth": "20",
    "hundredth": "100", "once": "1", "twice": "2", "thrice": "3", "single": "1", "double": "2", "triple": "3",
    "dozen": "12", "half": "0.5", "pair": "2", "both": "2", "duo": "2", "trio": "3", "quartet": "4",
}
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """Digit-string numbers (thousands separators removed), e.g. '1,200' -> '1200', '3rd' -> '3'."""
    out = set()
    for match in NUM_RE.finditer(text):
        value = match.group(0)
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", value):
            value = value.replace(",", "")
        out.update(v for v in re.split(r",", value) if v)
    return {v.rstrip(".") for v in out}


def number_words(text: str) -> set[str]:
    found = set()
    for w in words(text.lower()):
        base = w.split("-")[0]
        if base in NUMBER_WORDS:
            found.add(NUMBER_WORDS[base])
    for w in re.findall(r"[a-z]+-[a-z]+", text.lower()):        # twenty-five
        a, b = w.split("-", 1)
        if a in NUMBER_WORDS and b in NUMBER_WORDS and int(float(NUMBER_WORDS[a])) % 10 == 0:
            found.add(str(int(float(NUMBER_WORDS[a])) + int(float(NUMBER_WORDS[b]))))
    return found


def number_check(candidate: str, sources: list[str]) -> tuple[set, set]:
    """(numbers of the sources missing from the candidate, numbers of the candidate not in any source).

    Spelled-out numbers on either side count as present ("three" == "3", "first" == "1")."""
    src_digits = set().union(*(numbers(s) for s in sources))
    src_words = set().union(*(number_words(s) for s in sources))
    cand_digits, cand_words = numbers(candidate), number_words(candidate)
    missing = {n for n in src_digits if n not in cand_digits and n not in cand_words}
    added = {n for n in cand_digits if n not in src_digits and n not in src_words}
    return missing, added


NEGATION = re.compile(r"\b(not|no|never|none|neither|nor|without|nobody|nothing|nowhere|cannot)\b|n['’]t\b",
                      re.IGNORECASE)
NAME_STOP = frozenset("""The A An In On At Of For From By With And Or But As After Before During Since Until When
While Although Though Because If That This These Those It Its He She His Her They Their There Here Who Whom Whose
What Which Where Why How Despite Following According Among Between Under Over About Into Onto Upon Within""".split())


def name_tokens(text: str) -> set[str]:
    """Capitalized tokens (2+ chars) other than sentence-start function words; digits excluded."""
    toks = re.findall(r"\b[A-Z][A-Za-zÀ-ɏ'’.\-]+", text)
    return {t.rstrip(".'’").replace("’s", "").replace("'s", "") for t in toks
            if t not in NAME_STOP and len(t.rstrip(".")) > 1}


def strip_fence(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    return (match.group(1), True) if match else (stripped, False)


def parse_json(text: str):
    """(value, marker). A JSON object missing exactly one final closing brace (seen with
    finish_reason stop) is restored and reported as "brace"."""
    body, fenced = strip_fence(text or "")
    try:
        return json.loads(body), fenced
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        value = json.loads(body + "}")
    except (json.JSONDecodeError, TypeError):
        return None, fenced
    return (value, "brace") if isinstance(value, dict) else (None, fenced)


THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
REWRITE_CONTAM = re.compile(
    r"###|final answer|\banswer\s*:|\bquestion\s*:|\bfact\s*:|\brewrit(e|ten|ing)\b|^\s*(here|sure|okay)\b|"
    r"\bthe (original|given|provided) (fact|statement|text|sentence)\b|\bjson\b",
    re.IGNORECASE)
EXPLAIN_MARKER = re.compile(r"###|final answer|\banswer\s*:|\bquestion\s*:", re.IGNORECASE)
SOURCE_NOUN = r"(fact|passage|text|document|context|source|statement|sentence|information|input|prompt)"
# A reference to the provided source needs a preposition or citation verb pointing AT a source noun; "of"/"that"
# continuations ("the context of X", "the fact that X") and attributions ("as stated by the coach") are not.
SOURCE_REF = re.compile(
    r"\b(in|from|by|per|to|on|within) (the|this|that) (given |provided |above )?" + SOURCE_NOUN + r"\b(?! (of|that|which)\b)"
    r"|\b(given|provided|above) " + SOURCE_NOUN + r"\b"
    r"|\baccording to (the|this) (given |provided )?" + SOURCE_NOUN + r"\b(?! of\b)"
    r"|\bas (stated|mentioned|given|described|indicated|noted|confirmed|shown|specified) (in|by) (the|this) "
    r"(given |provided )?" + SOURCE_NOUN + r"\b(?! of\b)"
    r"|\bthe (given |provided )?(fact|context|passage|text|source|statement) (explicitly |clearly |also )?"
    r"(states|says|indicates|mentions|notes|shows|specifies)\b",
    re.IGNORECASE)
# The repair stages of the teacher run chose their open work with this earlier, broader rule (it also fires on
# attributions and idioms such as "as stated by the coach" or "in the context of the war"); it is kept only so
# teacher_generate.py reproduces those request sets. Selection uses SOURCE_REF.
REPAIR_SOURCE_REF = re.compile(
    r"\b(the|this|given|provided|above|that) (fact|passage|text|document|context|source|statement|sentence|"
    r"information)\b(?! (?:that|which))|\baccording to (the|this)\b|\bas (stated|mentioned|given|described) "
    r"(in|by|above)\b|\bthe fact (states|says|indicates|mentions)\b",
    re.IGNORECASE)
TAUTOLOGY = re.compile(r"\bthe answer is\b|\bcorrect answer\b|\bis correct\b|\bfixed answer\b|\bthe question\b",
                       re.IGNORECASE)
MAX_EXPLANATION_WORDS = 60


def sentences(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text.strip())
    return len([p for p in parts if p.strip()])


# --------------------------------------------------------------------------------------------- checks


def check_rewrite_choice(fact_text: str, choice: dict, k: int = 4) -> dict:
    """Validate one rewrite response; returns {"response_reject": reason|None, "candidates": [...], "flags": [...]}."""
    text = choice.get("text") or ""
    out = {"response_reject": None, "flags": [], "candidates": []}
    if choice.get("finish_reason") != "stop":
        out["response_reject"] = "truncated"
        return out
    if THINK_RE.search(text) or choice.get("reasoning_content"):
        out["response_reject"] = "think_block"
        return out
    value, fenced = parse_json(text)
    if fenced:
        out["flags"].append("closing_brace_restored" if fenced == "brace" else "json_fenced")
    if not isinstance(value, dict):
        out["response_reject"] = "json_invalid"
        return out
    items = value.get("rewrites")
    # List items given as one-string-field objects ([{"text": "..."}, ...]) are unwrapped (flag object_items);
    # anything else is a schema failure.
    if isinstance(items, list) and items and all(isinstance(x, dict) for x in items):
        if all(len(x) == 1 and isinstance(next(iter(x.values())), str) for x in items):
            items = [next(iter(x.values())) for x in items]
            out["flags"].append("object_items")
    if not isinstance(items, list) or not items or not all(isinstance(x, str) for x in items):
        out["response_reject"] = "schema"
        return out
    if len(items) != k:
        out["flags"].append(f"list_length_{len(items)}")
    if set(value) != {"rewrites"}:
        out["flags"].append("extra_keys")
    fact_words = len(words(fact_text))
    fact_norm = norm(fact_text)
    fact_names = name_tokens(fact_text)
    fact_neg = bool(NEGATION.search(fact_text))
    seen = set()
    for index, raw in enumerate(items):
        cand = raw.strip()
        reasons, flags = [], []
        n_words = len(words(cand))
        if not cand:
            reasons.append("empty")
        else:
            if REWRITE_CONTAM.search(cand) or THINK_RE.search(cand):
                reasons.append("contamination")
            if cand.endswith("?"):
                reasons.append("question_form")
            if n_words < max(3, 0.4 * fact_words):
                reasons.append("too_short")
            if n_words > 3 * fact_words + 40:
                reasons.append("too_long")
            missing, added = number_check(cand, [fact_text])
            if missing:
                reasons.append("number_missing")
            if added:
                reasons.append("number_added")
            if norm(cand) == fact_norm:
                reasons.append("copy_of_fact")
            elif norm(cand) in seen:
                reasons.append("duplicate")
            absent = sorted(t for t in fact_names if t.lower() not in cand.lower())
            if absent:
                flags.append("name_absent:" + "|".join(absent))
            if bool(NEGATION.search(cand)) != fact_neg:
                flags.append("polarity_mismatch")
            if "\n" in cand:
                flags.append("multiline")
        if not reasons:
            seen.add(norm(cand))
        out["candidates"].append({"index": index, "text": cand, "accepted": not reasons, "reasons": reasons,
                                  "flags": flags, "words": n_words})
    return out


def check_explanation_choice(fact: str, question: str, answer: str, choice: dict, source_ref=SOURCE_REF) -> dict:
    """Returns {"status": accepted|unsupported|invalid, "reasons": [...], "flags": [...], "explanation": str}."""
    text = choice.get("text") or ""
    res = {"status": "invalid", "reasons": [], "flags": [], "explanation": None, "supported": None}
    if choice.get("finish_reason") != "stop":
        res["reasons"].append("truncated")
        return res
    if THINK_RE.search(text) or choice.get("reasoning_content"):
        res["reasons"].append("think_block")
        return res
    value, fenced = parse_json(text)
    if fenced:
        res["flags"].append("closing_brace_restored" if fenced == "brace" else "json_fenced")
    if not isinstance(value, dict):
        res["reasons"].append("json_invalid")
        return res
    supported, explanation = value.get("supported"), value.get("explanation")
    if not isinstance(supported, bool) or not isinstance(explanation, str):
        res["reasons"].append("schema")
        return res
    if set(value) != {"supported", "explanation"}:
        res["flags"].append("extra_keys")
    explanation = explanation.strip()
    res["supported"] = supported
    res["explanation"] = explanation
    if not supported:
        res["status"] = "unsupported"
        if explanation:
            res["flags"].append("unsupported_with_text")
        return res
    reasons = res["reasons"]
    if not explanation:
        reasons.append("empty_explanation")
    else:
        if EXPLAIN_MARKER.search(explanation) or THINK_RE.search(explanation):
            reasons.append("marker_contamination")
        if source_ref.search(explanation):
            reasons.append("source_reference")
        if TAUTOLOGY.search(explanation):
            reasons.append("answer_tautology")
        if len(words(explanation)) > MAX_EXPLANATION_WORDS:
            reasons.append("too_long")
        if "\n" in explanation:
            reasons.append("multiline")
        if norm(explanation) == norm(question):
            reasons.append("restates_question")
        _, added = number_check(explanation, [fact, question, answer])
        if added:
            reasons.append("number_not_in_inputs")
        if sentences(explanation) > 2:
            res["flags"].append("over_two_sentences")
        if norm(answer) and norm(answer) not in norm(explanation):
            res["flags"].append("answer_not_mentioned")
    res["status"] = "invalid" if reasons else "accepted"
    return res


# --------------------------------------------------------------------------------------------- chain merge


def _attempt_rows(results_by_stage: dict, stages, prefix: str):
    for stage in stages:
        for rid, row in sorted(results_by_stage.get(stage, {}).items()):
            if rid.startswith(prefix):
                yield stage, rid, row


def merge_rewrites(results_by_stage, stages, fact_by_case, k=4):
    """{case: {"accepted": [...], "rejected": [...], "attempts": n}} in stage order."""
    out = defaultdict(lambda: {"accepted": [], "rejected": [], "attempts": 0, "response_rejects": [],
                               "flags": []})
    for stage, rid, row in _attempt_rows(results_by_stage, stages, "rw:"):
        case = rid.split(":", 1)[1]
        fact = fact_by_case[case]
        slot = out[case]
        slot["attempts"] += 1
        for ci, choice in enumerate(row.get("choices") or []):
            check = check_rewrite_choice(fact["text"], choice, k)
            if check["response_reject"]:
                slot["response_rejects"].append({"stage": stage, "reason": check["response_reject"],
                                                 "request_sha256": row.get("request_sha256")})
                continue
            slot["flags"].extend(check["flags"])
            taken = {norm(a["text"]) for a in slot["accepted"]}
            for cand in check["candidates"]:
                entry = {"stage": stage, "choice": ci, "index": cand["index"], "text": cand["text"],
                         "flags": cand["flags"], "reasons": list(cand["reasons"]),
                         "request_sha256": row.get("request_sha256"),
                         "prompt_version": (row.get("meta") or {}).get("prompt_version")}
                if cand["accepted"] and norm(cand["text"]) in taken:
                    entry["reasons"] = ["duplicate"]
                if not entry["reasons"] and len(slot["accepted"]) < k:
                    slot["accepted"].append(entry)
                    taken.add(norm(cand["text"]))
                else:
                    if not entry["reasons"]:
                        entry["reasons"] = ["surplus"]
                    slot["rejected"].append(entry)
    return out


def merge_explanations(results_by_stage, stages, qa_by_id, fact_by_case, source_ref=SOURCE_REF):
    """{qa_id: {"verdict": accepted|unsupported|None, "attempts": [...]}}; first verdict wins."""
    out = {}
    for stage in stages:
        for rid, row in sorted(results_by_stage.get(stage, {}).items()):
            if not rid.startswith(("ex:", "exh:")):
                continue
            qid = rid.split(":", 1)[1]
            item = qa_by_id.get(qid)
            if item is None:
                continue
            slot = out.setdefault(qid, {"verdict": None, "winner": None, "attempts": []})
            for ci, choice in enumerate(row.get("choices") or []):
                check = check_explanation_choice(fact_by_case[item["case_id"]]["text"], item["question"],
                                                 item["answer"], choice, source_ref)
                attempt = {"stage": stage, "choice": ci, **check, "request_sha256": row.get("request_sha256"),
                           "prompt_version": (row.get("meta") or {}).get("prompt_version"),
                           "raw": choice.get("text"), "finish_reason": choice.get("finish_reason")}
                slot["attempts"].append(attempt)
                if slot["verdict"] is None and check["status"] in ("accepted", "unsupported"):
                    slot["verdict"] = check["status"]
                    slot["winner"] = len(slot["attempts"]) - 1
    return out


def chain_state(results_by_stage, stages, fact_by_case, qa_by_id, k=4, include_rewrites=True,
                source_ref=REPAIR_SOURCE_REF):
    """Open work after ``stages``: rewrites still needed per case and explanation ids without a verdict."""
    state = {"rewrites_needed": {}, "explanations_open": set()}
    if include_rewrites:
        merged = merge_rewrites(results_by_stage, stages, fact_by_case, k)
        for case in fact_by_case:
            state["rewrites_needed"][case] = k - len(merged[case]["accepted"]) if case in merged else k
    merged_ex = merge_explanations(results_by_stage, stages, qa_by_id, fact_by_case, source_ref)
    for qid in qa_by_id:
        if merged_ex.get(qid, {}).get("verdict") is None:
            state["explanations_open"].add(qid)
    return state


# --------------------------------------------------------------------------------------------- select


def read_stage(responses: Path, stage: str) -> dict:
    rows = {}
    for path in sorted((responses / stage).glob("responses*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok"):
                rows[row["id"]] = row
    return rows


def command_select(args) -> None:
    facts = [json.loads(l) for l in open(args.facts) if l.strip()]
    qa = [json.loads(l) for l in open(args.qa) if l.strip()]
    fact_by_case = {f["case_id"]: f for f in facts}
    responses = Path(args.responses)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = args.rewrites_per_fact
    results = {stage: read_stage(responses, stage) for stage in TRAIN_CHAIN + HELDOUT_CHAIN}

    rewrites = merge_rewrites(results, TRAIN_CHAIN, fact_by_case, k)
    rw_rows, rejections, short = [], [], {}
    counts = Counter()
    flag_counts = Counter()
    for fact in facts:
        slot = rewrites.get(fact["case_id"])
        if slot is None:
            short[fact["case_id"]] = 0
            counts["facts_without_response"] += 1
            continue
        for rank, entry in enumerate(slot["accepted"]):
            rw_rows.append({"fact_id": fact["fact_id"], "case_id": fact["case_id"], "rank": rank, **entry})
            for flag in entry["flags"]:
                flag_counts["rewrite:" + flag.split(":")[0]] += 1
        for entry in slot["rejected"]:
            rejections.append({"kind": "rewrite", "case_id": fact["case_id"], **entry})
            for reason in entry["reasons"]:
                counts["rewrite_candidate_rejected:" + reason] += 1
        for rr in slot["response_rejects"]:
            rejections.append({"kind": "rewrite_response", "case_id": fact["case_id"], **rr})
            counts["rewrite_response_rejected:" + rr["reason"]] += 1
        if len(slot["accepted"]) < k:
            short[fact["case_id"]] = len(slot["accepted"])
        counts[f"facts_with_{len(slot['accepted'])}_rewrites"] += 1
    by_stage = Counter(r["stage"] for r in rw_rows)

    ex_rows, quarantine = [], []
    for split, chain in (("train", TRAIN_CHAIN), ("heldout", HELDOUT_CHAIN)):
        items = {q["qa_id"]: q for q in qa if q["split"] == split}
        merged = merge_explanations(results, chain, items, fact_by_case)
        for qid, item in items.items():
            slot = merged.get(qid, {"verdict": None, "winner": None, "attempts": []})
            verdict = slot["verdict"]
            status = verdict if verdict else "fallback"
            winner = slot["attempts"][slot["winner"]] if slot["winner"] is not None else None
            row = {"qa_id": qid, "case_id": item["case_id"], "split": split, "status": status,
                   "explanation": winner["explanation"] if status == "accepted" else None,
                   "stage": winner["stage"] if winner else None,
                   "request_sha256": winner["request_sha256"] if winner else None,
                   "prompt_version": winner["prompt_version"] if winner else None,
                   "flags": winner["flags"] if winner else [], "attempts": len(slot["attempts"]),
                   "failed_attempt_reasons": [a["reasons"] for a in slot["attempts"] if a["status"] == "invalid"]}
            ex_rows.append(row)
            counts[f"{split}:explanation:{status}"] += 1
            if winner:
                counts[f"{split}:explanation_winner_stage:{winner['stage']}"] += 1
            for flag in row["flags"]:
                flag_counts[f"{split}:explanation:{flag}"] += 1
            for a in slot["attempts"]:
                if a["status"] == "invalid":
                    rejections.append({"kind": "explanation", "qa_id": qid, "split": split, "stage": a["stage"],
                                       "reasons": a["reasons"], "raw": a["raw"],
                                       "finish_reason": a["finish_reason"], "request_sha256": a["request_sha256"]})
                    for reason in a["reasons"]:
                        counts[f"{split}:explanation_attempt_rejected:{reason}"] += 1
            if status == "unsupported":
                # ``policy`` is part of the hashed quarantine file and is kept verbatim.
                quarantine.append({"qa_id": qid, "case_id": item["case_id"], "split": split,
                                   "question": item["question"], "answer": item["answer"],
                                   "fact": fact_by_case[item["case_id"]]["text"],
                                   "raw": winner["raw"], "stage": winner["stage"],
                                   "request_sha256": winner["request_sha256"],
                                   "policy": ("train: excluded from both training arms (identical ids), kept here "
                                              "for review" if split == "train" else
                                              "heldout: kept in dev with its answer-only rendering, flagged")})

    def dump(name, rows):
        path = out / name
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return {"path": name, "sha256": sha_file(path), "records": len(rows)}

    summary = {
        "schema": "lexa.wikidyk_selection.v1", "validator_version": VALIDATOR_VERSION,
        "facts": {"sha256": sha_file(args.facts), "records": len(facts)},
        "qa": {"sha256": sha_file(args.qa), "records": len(qa)},
        "rewrites_per_fact": k,
        "outputs": {"rewrites": dump("rewrites.jsonl", rw_rows), "explanations": dump("explanations.jsonl", ex_rows),
                    "quarantine": dump("quarantine.jsonl", quarantine),
                    "rejections": dump("rejections.jsonl", rejections)},
        "counts": dict(sorted(counts.items())), "flags": dict(sorted(flag_counts.items())),
        "rewrites": {"accepted": len(rw_rows), "target": k * len(facts), "facts_short": len(short),
                     "accepted_by_stage": dict(by_stage), "short_histogram": dict(Counter(short.values()))},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"rewrites": summary["rewrites"],
                      "explanations": {k2: v for k2, v in summary["counts"].items() if ":explanation:" in k2}}),
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--facts", default="data/wikidyk/inputs/facts.jsonl")
    s.add_argument("--qa", default="data/wikidyk/inputs/qa.jsonl")
    s.add_argument("--responses", default="data/wikidyk/teacher",
                   help="teacher_generate.py output root (holds <stage>/responses*.jsonl)")
    s.add_argument("--out", default="data/wikidyk/selection")
    s.add_argument("--rewrites-per-fact", type=int, default=4)
    args = parser.parse_args()
    command_select(args)


if __name__ == "__main__":
    main()
