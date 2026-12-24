"""Train a tiny random Qwen3 offline and round-trip its LexA weights."""
from copy import deepcopy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lexa.bank import Vocabulary
from lexa.bank_optimizer import build_optimizer
from lexa.config import LEXA_DEFAULTS
from lexa.model import AdapterModel
from lexa.batched_generation import batched_greedy_generate

torch.manual_seed(42)
base = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16, pad_token_id=0))
fresh = deepcopy(base)
records = [[1, 2, 3, 4, 5], [1, 2, 6, 7, 8]]
bank = Vocabulary.mine(records, capacity=16)
config = dict(LEXA_DEFAULTS, method="lexa", rank=16, seed=42, dense_lr=3e-4, bank_lr=3e-3)
model = AdapterModel(base, bank, config).train()
optimizer = build_optimizer(model.optimizer_groups(config), config)
for record in records:
    ids = torch.tensor([record])
    optimizer.zero_grad()
    loss = model(ids, labels=ids).loss
    loss.backward()
    optimizer.step()
    print(f"loss {loss.item():.4f}")

restored = AdapterModel(fresh, Vocabulary.from_dict(bank.to_dict()), config)
restored.load_adapter_state(model.adapter_state())
model.eval()
restored.eval()
with torch.no_grad():
    torch.testing.assert_close(model(ids).logits, restored(ids).logits)
    result = batched_greedy_generate(restored, [[1, 2]], [[True, True]], 0, {5}, set(), [4])
    print("Reloaded adapter. Generated token IDs", result.token_ids[0])
