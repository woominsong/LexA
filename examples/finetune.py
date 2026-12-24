"""Train on a UTF-8 file with one document per line, then generate from a prompt."""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lexa.bank import Vocabulary
from lexa.bank_optimizer import build_optimizer
from lexa.batched_generation import batched_greedy_generate
from lexa.config import LEXA_DEFAULTS
from lexa.model import AdapterModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--revision")
    p.add_argument("--output", type=Path, default=Path("outputs/adapter.pt"))
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--storage", choices=["device", "cpu"], default="device")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--prompt", default="The capital of France is")
    args = p.parse_args()
    if args.output.exists():
        p.error(f"Choose a new output path. {args.output} already exists.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("Use a BF16-capable GPU or run on CPU")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    with args.data.open(encoding="utf-8") as handle:
        records = [tokenizer.encode(line.strip(), add_special_tokens=False) for line in handle if line.strip()]
    if not records or any(not 2 <= len(r) <= args.max_length for r in records):
        p.error("Provide documents with 2 to --max-length tokens each.")
    bank = Vocabulary.mine(records, args.capacity)
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(device)
    cfg = dict(LEXA_DEFAULTS, method="lexa", rank=args.rank, seed=42, dense_lr=3e-4, bank_lr=3e-3,
               lexical_storage=args.storage, model=args.model, revision=args.revision)
    model = AdapterModel(base, bank, cfg).train()
    optimizer = build_optimizer(model.optimizer_groups(cfg), cfg)
    for step, record in enumerate(records, start=1):
        ids = torch.tensor([record], device=device)
        optimizer.zero_grad()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model(ids, labels=ids).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        optimizer.step()
        print(f"step {step}/{len(records)}  loss {loss.item():.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=cfg, vocabulary=bank.to_dict(), adapter=model.adapter_state()), args.output)
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    model.eval()
    with torch.no_grad():
        result = batched_greedy_generate(
            model, [prompt], [[True] * len(prompt)], tokenizer.eos_token_id,
            {tokenizer.eos_token_id}, set(tokenizer.all_special_ids), [32])
    print(tokenizer.decode(result.token_ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
