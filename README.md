<h1 align="center">LexA: Scaling Language Model Adaptation<br>Beyond GPU Memory</h1>

<p align="center">
  <a href="https://woominsong.github.io/lexa/"><img src="https://img.shields.io/badge/Preprint-2026-4b44ce.svg" alt="Preprint 2026"></a>
  <a href="https://woominsong.github.io/lexa/"><img src="https://img.shields.io/badge/Project-Page-2ea44f.svg" alt="Project page"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-2463a8.svg" alt="Cite LexA with BibTeX"></a>
</p>

<p align="center">
  <a href="https://woominsong.github.io/">Woomin Song</a><sup>1,*</sup> ·
  <a href="https://thejb.ai/">JB Kim</a><sup>1,*</sup> ·
  <a href="https://choidae1.github.io/">Daewon Choi</a><sup>1</sup> ·
  <a href="https://www.linkedin.com/in/saket-dingliwal/">Saket Dingliwal</a><sup>2,†</sup> ·
  <a href="https://alinlab.kaist.ac.kr/shin.html">Jinwoo Shin</a><sup>1,‡</sup> ·
  <a href="https://www.isi.edu/people-galstyan/">Aram Galstyan</a><sup>3,‡</sup><br>
  <sup>1</sup>KAIST &nbsp;&nbsp; <sup>2</sup>Together AI &nbsp;&nbsp; <sup>3</sup>Amazon AGI<br>
  <sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Work done at Amazon &nbsp;&nbsp; <sup>‡</sup>Corresponding authors
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#fine-tune-on-your-own-text">Fine-tune on your own text</a> ·
  <a href="#use-lexa-in-a-training-loop">PyTorch example</a>
</p>

**LexA scales trainable capacity in CPU memory.** It stores learned vectors for
token sequences in a lexical bank on the CPU. A compact adapter on the GPU
retrieves the vectors it needs and combines them with the current hidden state.

<p align="center">
  <img src="assets/lexa.png" width="40%" alt="LexA fetches matching n-gram vectors from a CPU bank and gates their sum with the current hidden state alongside a frozen projection.">
  &nbsp;
  <img src="assets/bio-residency.png" width="53%" alt="On synthetic biographies, LexA accuracy increases from 26.65% to 88.76% as the bank grows from 4K to 128K entries at 10.10M GPU-resident adapter parameters.">
</p>

On the synthetic biography benchmark, growing the bank from **4K to 128K entries**
raised held-out QA accuracy from **26.65% to 88.76%** while keeping the GPU-resident
adapter parameter count fixed at **10.10M**.

## Quickstart

Use Python 3.10+ and PyTorch 2.10+. From the repository root, run

```bash
python -m pip install -e ".[examples]"
python examples/quickstart.py
```

The [offline example](examples/quickstart.py) trains a tiny random Qwen3 on CPU,
reloads the adapter into a fresh copy of the backbone, checks that the logits match
and generates a short continuation. It needs no pretrained weights or datasets.

## Fine-tune on your own text

Replace [examples/train.txt](examples/train.txt) with a UTF-8 file containing one
document per line. The example takes one optimizer step per document for one pass.

```bash
python examples/finetune.py examples/train.txt \
    --model Qwen/Qwen3-0.6B-Base --rank 16 --capacity 4096 \
    --storage cpu --output outputs/adapter.pt --prompt "The capital of Portugal is"
```

| Option | What it controls |
| --- | --- |
| `--capacity` | Maximum number of n-grams in the bank. Each projection learns its own vector per key. |
| `--rank` | Width of the low-rank projections and each lexical vector. |
| `--storage cpu` | Keep the bank and AdamW moments in host memory. The backbone can still run on the GPU. |
| `--storage device` | Keep the bank on the same device as the backbone (default). |
| `--revision` | Pin the model and tokenizer to the same Hugging Face revision. |

The [fine-tuning example](examples/finetune.py) accepts 2–256 tokens per document by
default. CUDA execution uses BF16 and Triton. Install `.[cuda]` with a compatible
CUDA build of PyTorch.

## Use LexA in a training loop

LexA looks up the one-, two- and three-token sequences ending at each position.
A context-dependent gate controls how much the retrieved vectors contribute to
the frozen projection's output. The same phrase can produce different updates
in different contexts.

Place the backbone on one device before attaching LexA. [AdapterModel](src/lexa/model.py)
freezes the backbone and wraps the seven attention and MLP projections in each layer.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lexa.bank import Vocabulary
from lexa.bank_optimizer import build_optimizer
from lexa.config import LEXA_DEFAULTS
from lexa.model import AdapterModel

name = "Qwen/Qwen3-0.6B-Base"
tokenizer = AutoTokenizer.from_pretrained(name)
base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
texts = ["The capital of France is Paris.", "The capital of Portugal is Lisbon."]
records = tokenizer(texts, add_special_tokens=False).input_ids
bank = Vocabulary.mine(records, capacity=4096)
cfg = dict(LEXA_DEFAULTS, method="lexa", rank=16, seed=42, dense_lr=3e-4, bank_lr=3e-3)
model = AdapterModel(base, bank, cfg).train()
optimizer = build_optimizer(model.optimizer_groups(cfg), cfg)

for record in records:
    ids = torch.tensor([record], device=base.device)
    optimizer.zero_grad()
    loss = model(ids, labels=ids).loss
    loss.backward()
    optimizer.step()
```

Mine keys from unpadded training records. For padded batches, pass an attention
mask and set ignored labels to `-100`. With CPU storage, use
[build_optimizer](src/lexa/bank_optimizer.py) and `model.adapter_state()` to handle
[deferred AdamW updates](src/lexa/lazy_bank.py).

<details>
<summary><b>Load the adapter saved by finetune.py</b></summary>

```python
import torch
from transformers import AutoModelForCausalLM
from lexa.bank import Vocabulary
from lexa.model import AdapterModel

state = torch.load("outputs/adapter.pt", map_location="cpu", weights_only=True)
cfg = state["config"]
base = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"])
model = AdapterModel(base, Vocabulary.from_dict(state["vocabulary"]), cfg)
model.load_adapter_state(state["adapter"])
model.eval()
```

For greedy decoding with a KV cache, see [finetune.py](examples/finetune.py).

</details>

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Tests that require CUDA or external datasets skip when those resources are unavailable.

## Citation

```bibtex
@misc{song2026lexa,
  author = {Song, Woomin and Kim, JB and Choi, Daewon and Dingliwal, Saket and Shin, Jinwoo and Galstyan, Aram},
  title  = {{LexA}: Scaling Language Model Adaptation Beyond {GPU} Memory},
  year   = {2026},
  url    = {https://woominsong.github.io/lexa/}
}
```

## Paper experiments

The examples above rank raw token sequences by frequency. The paper experiments
use [canonical token IDs](src/lexa/token_canonical.py) and [TF-IDF mining](scripts/bank/mine.py).
The experiment trainer saves snapshots with run metadata. Use
[load_checkpoint](scripts/eval/common.py) to load them.

- [Reproduce the rank-16 LexA and LoRA comparisons on Bio and WikiDYK](configs/README.md)
- [Build the WikiDYK training stream with teacher-generated rewrites and explanations](scripts/data/wikidyk/README.md)
