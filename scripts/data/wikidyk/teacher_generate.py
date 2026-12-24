#!/usr/bin/env python3
"""Teacher generation: four fact rewrites per fact and one short explanation per QA.

Teacher: Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 (non-thinking Instruct checkpoint) served by a
local vLLM OpenAI-compatible server with its native chat template (``/chat/completions``);
see ``run.sh`` for the server command. Inputs are ``prepare_inputs.py``'s ``facts.jsonl`` and
``qa.jsonl``; a request carries only a fact, a training question and its released answer.

Request types (``queue`` = case id, so a case's requests stay in one shard):

* rewrite      ``rw:<case>``      -> ``{"rewrites": [4 strings]}``
* explanation  ``ex:<qa_id>``     -> ``{"supported": bool, "explanation": str}``
  (``exh:<qa_id>`` for the 512 held-out QA, in their own stages)

Stages, each a request namespace under ``<out>/<stage>/``:

* ``generate``: every rewrite and every training explanation request;
* ``repair1``, ``repair2``: only the work still open after the earlier stages of the chain
  (rewrite: fewer than four accepted unique rewrites; explanation: no accepted explanation and
  no supported=false verdict, or no response), same prompt, seed ``42 + 1000 * attempt``;
* ``heldout``, ``heldout_repair1``, ``heldout_repair2``: the same for the held-out QA.

Sampling: temperature 0.7, top_p 0.9, top_k 20, min_p 0, n 1; max_tokens 512 (rewrite) and
192 (explanation). vLLM sampling with a per-request seed is not bit-reproducible across
hardware or batch composition, so a rerun produces different text; the selection and stream
builders are deterministic given the responses.

Every request and response is appended to ``<stage>/{requests,responses}[.shard-I-of-N].jsonl``
as it completes; a rerun skips request ids that already have a successful response.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
from pathlib import Path
import time

from validate import HELDOUT_CHAIN, TRAIN_CHAIN, chain_state
from wikidyk_common import read_jsonl, sha_text

TEACHER = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
TEACHER_REVISION = "5a5a776300a41aaa681dd7ff0106608ef2bc90db"
SEED = 42
REPAIR_SEED_OFFSET = 1000
REWRITES_PER_FACT = 4
RETRY_FAILED_ROUNDS = 1
PARAMS = {
    "rewrite": {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "min_p": 0.0, "max_tokens": 512, "n": 1},
    "explain": {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "min_p": 0.0, "max_tokens": 192, "n": 1},
}

# The prompt version label and the prompt hash are recorded in every request and flow into the
# training records' metadata.
PROMPT_VERSION = "v2"
PROMPT = {
    "rewrite_system": (
        "You rewrite short factual statements for knowledge learning. Preserve every named entity, date, number, "
        "polarity and relation. Add no external knowledge. Return JSON only. Vary syntax and wording naturally; "
        "do not change what is true."),
    "rewrite_user": (
        "Fact: {fact}\n"
        "Return {{\"rewrites\": [four distinct standalone rewrites of this fact, each a plain string]}}.\n"
        "Do not generate questions, answers, instructions, commentary or explanations of the rewriting process. "
        "Each rewrite must retain the fact's substantive information."),
    "explain_system": (
        "You write a brief, source-grounded factual explanation before a short answer. Use only the given fact. "
        "State the concrete entity/relation that supports the answer in one concise sentence. Do not merely "
        "restate the question or say the answer is correct because it is the answer. Do not invent intermediate "
        "reasoning, background facts or external evidence. Write as a standalone factual statement, without "
        "referring to a provided passage, document or hidden context. The answer may appear naturally in the "
        "explanation; do not hide it by making the statement vague. Do not cite the fact itself (no phrases such "
        "as \"as stated in the fact\" or \"according to the given fact\"). Return JSON only."),
    "explain_user": (
        "Fact: {fact}\n"
        "Question: {question}\n"
        "Fixed answer: {answer}\n"
        "\n"
        "Return {{\"supported\": true/false, \"explanation\": \"one concise sentence\"}}.\n"
        "If the fixed answer is not supported by the fact, use supported=false and an empty explanation. Do not "
        "repair or change the question/answer using outside knowledge."),
}
PROMPT_SHA256 = hashlib.sha256(json.dumps(PROMPT, sort_keys=True).encode()).hexdigest()

# The teacher may see only these input fields; any other field (in particular an official
# evaluation question or answer) stops the run.
FACT_FIELDS = {"fact_id", "case_id", "source_index", "year", "text"}
QA_FIELDS = {"qa_id", "case_id", "fact_id", "source_index", "generated_qa_index", "question", "answer",
             "references", "year", "split"}


def load_inputs(facts_path, qa_path):
    facts = read_jsonl(facts_path)
    qa = read_jsonl(qa_path)
    for fact in facts:
        assert set(fact) == FACT_FIELDS and fact["fact_id"].startswith("wdk:fact:"), fact.get("fact_id")
    for item in qa:
        assert set(item) == QA_FIELDS and item["qa_id"].startswith("wdk:qa:"), item.get("qa_id")
        assert item["split"] in ("train", "heldout"), item["qa_id"]
    fact_by_case = {f["case_id"]: f for f in facts}
    assert len(fact_by_case) == len(facts), "duplicate case ids in facts"
    assert len({q["qa_id"] for q in qa}) == len(qa), "duplicate qa ids"
    return facts, qa, fact_by_case


def request_sha(request) -> str:
    body = {k: request[k] for k in ("messages", "params")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def rewrite_request(fact: dict, attempt: int = 0) -> dict:
    p = dict(PARAMS["rewrite"])
    p["seed"] = SEED + attempt * REPAIR_SEED_OFFSET
    return {"id": f"rw:{fact['case_id']}", "queue": fact["case_id"], "params": p,
            "messages": [{"role": "system", "content": PROMPT["rewrite_system"]},
                         {"role": "user", "content": PROMPT["rewrite_user"].format(fact=fact["text"])}],
            "meta": {"kind": "rewrite", "case_id": fact["case_id"], "fact_id": fact["fact_id"],
                     "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "attempt": attempt,
                     "fact_sha256": sha_text(fact["text"])}}


def explain_request(item: dict, fact: dict, attempt: int = 0) -> dict:
    p = dict(PARAMS["explain"])
    p["seed"] = SEED + attempt * REPAIR_SEED_OFFSET
    prefix = "exh" if item["split"] == "heldout" else "ex"
    user = PROMPT["explain_user"].format(fact=fact["text"], question=item["question"], answer=item["answer"])
    return {"id": f"{prefix}:{item['qa_id']}", "queue": item["case_id"], "params": p,
            "messages": [{"role": "system", "content": PROMPT["explain_system"]},
                         {"role": "user", "content": user}],
            "meta": {"kind": "explanation", "case_id": item["case_id"], "qa_id": item["qa_id"],
                     "split": item["split"], "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256,
                     "attempt": attempt, "fact_sha256": sha_text(fact["text"]),
                     "question_sha256": sha_text(item["question"]), "answer_sha256": sha_text(item["answer"])}}


def results(out: Path, stage: str) -> dict:
    """Successful response rows of a stage, over every shard file."""
    rows = {}
    for path in sorted((out / stage).glob("responses*.jsonl")):
        for line in path.open():
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line still being appended by a concurrent shard
                if row.get("ok"):
                    rows[row["id"]] = row
    return rows


def stage_requests(out: Path, stage: str, facts, qa, fact_by_case) -> list:
    heldout = stage in HELDOUT_CHAIN
    chain = HELDOUT_CHAIN if heldout else TRAIN_CHAIN
    attempt = chain.index(stage)
    items = [q for q in qa if (q["split"] == "heldout") == heldout]
    if attempt == 0:
        requests = [] if heldout else [rewrite_request(f) for f in facts]
        requests += [explain_request(q, fact_by_case[q["case_id"]]) for q in items]
        return requests
    prior = {s: results(out, s) for s in chain[:attempt]}
    state = chain_state(prior, chain[:attempt], fact_by_case, {q["qa_id"]: q for q in items},
                        REWRITES_PER_FACT, include_rewrites=not heldout)
    requests = []
    if not heldout:
        for f in facts:
            if state["rewrites_needed"].get(f["case_id"], 0) > 0:
                requests.append(rewrite_request(f, attempt))
    for q in items:
        if q["qa_id"] in state["explanations_open"]:
            requests.append(explain_request(q, fact_by_case[q["case_id"]], attempt))
    return requests


def shard_of(request, num_shards: int) -> int:
    return int(hashlib.sha256(str(request["queue"]).encode()).hexdigest()[:8], 16) % num_shards


def interleave(requests):
    """Round-robin over queues so that one case cannot monopolize the server."""
    queues = collections.OrderedDict()
    for r in requests:
        queues.setdefault(r["queue"], []).append(r)
    order, lanes = [], [collections.deque(v) for v in queues.values()]
    while lanes:
        for lane in list(lanes):
            order.append(lane.popleft())
            if not lane:
                lanes.remove(lane)
    return order


async def run_stage(out: Path, stage: str, requests: list, args) -> int:
    import aiohttp

    sdir = out / stage
    sdir.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in requests]
    assert len(ids) == len(set(ids)), f"{stage}: duplicate request ids"
    done = set(results(out, stage))
    todo = interleave([r for r in requests if r["id"] not in done])
    total, completed, failed = len(todo), 0, 0
    started = last = time.monotonic()
    print(json.dumps({"stage": stage, "requests": len(requests), "already_done": len(done), "todo": total}),
          flush=True)
    suffix = f".shard-{args.shard}-of-{args.num_shards}" if args.num_shards > 1 else ""
    req_log = (sdir / f"requests{suffix}.jsonl").open("a")
    resp_log = (sdir / f"responses{suffix}.jsonl").open("a")
    sem = asyncio.Semaphore(args.concurrency)
    url = f"{args.base_url}/chat/completions"

    async def one(session, request):
        nonlocal completed, failed, last
        params = dict(request["params"])
        # top_k and min_p are vLLM extensions of the OpenAI body.
        extra = {key: params.pop(key) for key in ("top_k", "min_p")}
        body = {"model": args.model_name, **params, **extra, "messages": request["messages"]}
        rsha = request_sha(request)
        async with sem:
            t0 = time.monotonic()
            row = {"id": request["id"], "stage": stage, "request_sha256": rsha, "model": TEACHER,
                   "revision": TEACHER_REVISION, "params": request["params"], "meta": request["meta"]}
            for attempt in range(3):
                try:
                    async with session.post(url, json=body) as resp:
                        payload = await resp.json()
                    if "choices" not in payload:
                        raise RuntimeError(str(payload)[:500])
                    choices = [{"text": c["message"]["content"], "finish_reason": c.get("finish_reason"),
                                "reasoning_content": c["message"].get("reasoning_content")}
                               for c in payload["choices"]]
                    row.update(ok=True, choices=choices, usage=payload.get("usage"),
                               seconds=round(time.monotonic() - t0, 2), attempts=attempt + 1)
                    break
                except Exception as error:  # noqa: BLE001 - recorded and retried
                    row.update(ok=False, error=f"{type(error).__name__}: {error}"[:1000])
                    await asyncio.sleep(2 * (attempt + 1))
            row["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            req_log.write(json.dumps({"id": request["id"], "request_sha256": rsha, **request},
                                     ensure_ascii=False) + "\n")
            resp_log.write(json.dumps(row, ensure_ascii=False) + "\n")
            req_log.flush()
            resp_log.flush()
            completed += 1
            failed += not row["ok"]
            now = time.monotonic()
            if now - last > 60 or completed == total:
                last = now
                rate = completed / (now - started)
                print(json.dumps({"stage": stage, "completed": completed, "total": total, "failed": failed,
                                  "eta_seconds": round((total - completed) / rate) if rate else None}),
                      flush=True)

    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    connector = aiohttp.TCPConnector(limit=args.concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        await asyncio.gather(*(one(session, r) for r in todo))
    req_log.close()
    resp_log.close()
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", default="data/wikidyk/inputs/facts.jsonl")
    parser.add_argument("--qa", default="data/wikidyk/inputs/qa.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/wikidyk/teacher"))
    parser.add_argument("--stages", default=",".join(TRAIN_CHAIN + HELDOUT_CHAIN),
                        help="comma list, run in order; a repair stage reads the earlier stages of its chain")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model-name", default="served")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--request-timeout", type=float, default=3600)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    facts, qa, fact_by_case = load_inputs(args.facts, args.qa)
    for stage in [s for s in args.stages.split(",") if s]:
        assert stage in TRAIN_CHAIN + HELDOUT_CHAIN, f"unknown stage {stage}"
        requests = stage_requests(args.out, stage, facts, qa, fact_by_case)
        if args.num_shards > 1:
            requests = [r for r in requests if shard_of(r, args.num_shards) == args.shard]
        for _ in range(1 + RETRY_FAILED_ROUNDS):
            if not asyncio.run(run_stage(args.out, stage, requests, args)):
                break


if __name__ == "__main__":
    main()
