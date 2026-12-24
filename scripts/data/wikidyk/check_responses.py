"""Verify saved teacher responses before running the original selection pipeline."""
import json
from pathlib import Path

import teacher_generate as teacher


def check(root):
    inputs = teacher.load_inputs(root / "inputs/facts.jsonl", root / "inputs/qa.jsonl")
    out = root / "teacher"
    for stage in teacher.TRAIN_CHAIN + teacher.HELDOUT_CHAIN:
        pending = {r["id"]: teacher.request_sha(r)
                   for r in teacher.stage_requests(out, stage, *inputs)}
        for path in sorted((out / stage).glob("responses*.jsonl")):
            with path.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not row.get("ok"):
                        continue
                    key = row["id"]
                    if (key not in pending or row.get("request_sha256") != pending.pop(key)
                            or row.get("stage") != stage or row.get("model") != teacher.TEACHER
                            or row.get("revision") != teacher.TEACHER_REVISION or not row.get("choices")):
                        raise ValueError(f"Unexpected, duplicate or incompatible response in {stage}: {key}")
        if pending:
            raise ValueError(f"{stage} lacks {len(pending)} responses. Resume generation before selection.")


if __name__ == "__main__":
    check(Path("data/wikidyk"))
