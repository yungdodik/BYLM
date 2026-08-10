<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="icons/logo_white.png">
  <img src="icons/logo_dark.png" alt="BYLM" width="120">
</picture>

# BYLM — Build Your Language Model

### Train your own language model. On your own machine. Without writing a line of code.

Pick a dataset. Clean it. Train a tokenizer. Design the model. Press start.<br>
Watch the loss curve fall, then talk to the thing you just built.

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-black.svg?style=flat-square)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/UI-QML%20%2F%20PyQt6-41CD52.svg?style=flat-square&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-682%20passing-brightgreen.svg?style=flat-square)](tests/)
[![Platform](https://img.shields.io/badge/Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-lightgrey.svg?style=flat-square)](#install)
[![100% local](https://img.shields.io/badge/cloud-none-blue.svg?style=flat-square)](#private-by-construction)

<br>

<img src="docs/media/hero.gif" alt="BYLM walkthrough" width="820">

</div>

---

## The problem

Every tutorial about training a language model starts the same way: install
CUDA, clone a repo, edit a YAML file you don't understand, run a script, read a
stack trace. Somewhere in there is a real idea — *your* data, *your* model — and
it drowns in setup.

BYLM is that idea with the setup removed. It's a desktop app. You click through
eight steps and come out the other side with a trained model, a chat window to
try it in, and a single readable Python file that shows exactly what was built.

**No cloud. No API keys. No telemetry. No account.** Your data never leaves the
machine, because there is nowhere for it to go.

---

## What you can actually do with it

|  | |
|---|---|
| 🧬 **Train from scratch** | A GPT-2 style decoder you design yourself — layers, width, heads, context window. Small enough to finish on a laptop GPU. |
| 🎛️ **Fine-tune a real model** | Point it at a HuggingFace repo, or one of your own earlier checkpoints, and adapt it with LoRA / QLoRA. |
| 📚 **Bring any data** | HuggingFace Hub datasets, or your own `.txt` / `.csv` / `.json` / `.jsonl` / `.xlsx` files and folders. |
| 🧹 **Clean it visually** | A preprocessing menu with live before/after preview. See what each cleaner does to your rows before you commit. |
| 🔤 **Train a tokenizer** | BPE / WordPiece / Unigram on your own text, or reuse a pretrained one. |
| 📉 **Watch it learn** | Live loss and perplexity curves, pause, resume, stop. Checkpoints every epoch plus a running best. |
| 💬 **Talk to it** | A built-in chat screen. Temperature, top-k, top-p, repetition penalty — all with plain-English explanations. |
| 📦 **Take it with you** | Export to `.pt` or `.safetensors`, and keep the generated `defs.py` that rebuilds the model in any Python script. |
| 🔌 **Work offline** | A global offline switch. Once your dataset and tokenizer are cached, unplug the network. |

---

## See it work

### Pick a dataset — from the Hub or from your own files

Search 100k+ HuggingFace datasets in-app, or drop in a folder of your own text.
BYLM guesses which columns matter, tells you when it can't, and shows you real
rows before you commit to anything.

<div align="center"><img src="docs/media/dataset.gif" alt="Choosing a dataset" width="760"></div>

### Design the model, and watch the cost update as you do

Every slider moves two numbers in real time: how many parameters your model will
have, and how much GPU memory it will need to train. No more finding out at
step 500 that it doesn't fit.

<div align="center"><img src="docs/media/architecture.gif" alt="Designing the architecture" width="760"></div>

### Train it, and actually see what's happening

Loss and perplexity, live. Pause it, resume it tomorrow, stop it and keep the
best checkpoint. Nothing starts training without you pressing the button.

<div align="center"><img src="docs/media/training.gif" alt="Training dashboard" width="760"></div>

### Then talk to the model you just built

<div align="center"><img src="docs/media/inference.gif" alt="Inference" width="760"></div>

---

## Install

### Windows — the easy way

Download the latest `BYLM-win64.zip` from [**Releases**](../../releases), unzip
it anywhere, run `BYLM.exe`. No Python, no pip, no PATH.

### From source — any platform

```bash
git clone https://github.com/yungdodik/BYLM.git
cd BYLM
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python main.py
```

**If you have an NVIDIA GPU**, install PyTorch from its own index *before* the
line above — the default PyPI wheel on Windows is CPU-only, and you'd lose GPU
training without being told:

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
```

Replace `cu130` with the CUDA version for your driver — [pytorch.org](https://pytorch.org/get-started/locally/)
picks it for you.

Python **3.13** recommended. A CUDA GPU is optional — BYLM runs on CPU and
simply hides the options your machine can't do (it probes for `bitsandbytes`,
CUDA and available precisions at startup and explains anything missing in plain
language, rather than crashing).

<details>
<summary><b>Hardware — what can I realistically train?</b></summary>

<br>

| Your machine | What's realistic |
|---|---|
| **CPU only** | A small from-scratch model (2–4 layers, 128–256 wide) on a few MB of text. Slow but it works, and it's the honest way to learn what the knobs do. |
| **6–8 GB GPU** | From-scratch models up to ~50M params, or QLoRA fine-tuning of a 1–3B model in 4-bit. |
| **12–16 GB GPU** | Comfortable from-scratch training, LoRA fine-tuning of 3–7B models. |
| **24 GB+** | 7B fine-tunes without much thought about it. |

BYLM's architecture step estimates your memory use before you start, and the
error messages tell you what to change ("lower the batch size from 32 to 16"),
not what threw.

</details>

<details>
<summary><b>Build the standalone executable yourself</b></summary>

<br>

```bash
python build_exe.py     # PyInstaller one-folder build, driven by BYLM.spec
```

Output lands in `dist/BYLM/`.

</details>

---

## How it works

Eight steps, and each one unlocks the next. You can't accidentally train on a
dataset you never preprocessed, or export a model that never trained — the app
enforces the order for you.

```
   dataset  →  preprocess  →  tokenizer  →  architecture
                                                  ↓
                export  ←  train  ←  hyperparameters
```

Behind the scenes, every project is a plain folder on your disk:

```
%APPDATA%\BYLM\projects\my-model\        (Windows)
~/.BYLM/projects/my-model/               (macOS / Linux)
│
├── config.json          every choice you made, as readable JSON
├── defs.py              ← the model itself, as Python. See below.
├── tokenizer/           your trained (or downloaded) tokenizer
├── datasets/            the cleaned, ready-to-train rows
├── checkpoints/         0.pth, 1.pth, ... and best.pth
├── logs/                the loss history behind the graph
└── exports/             whatever you exported
```

Nothing is hidden in a database. You can open every one of those files.

---

## Using `defs.py` — your model, as plain Python

This is the part that makes BYLM more than a toy.

When you set the architecture, BYLM writes a **single self-contained Python
file** into your project folder called `defs.py`. It isn't a config, and it
isn't a wrapper around some framework — it *is* your model: the attention, the
feed-forward blocks, the weight init, the tokenizer setup, the optimizer, the
data loading. Roughly 400 lines of commented PyTorch, generated from the choices
you clicked.

Which means two things:

- **You can read it.** Every non-obvious line has a comment explaining *why*.
  If you want to understand what you built, this file is the answer.
- **You can use it anywhere.** Any Python script with `torch` installed can
  import it and get a working model back. BYLM doesn't need to be running. BYLM
  doesn't even need to be installed.

### What it gives you

`exec`ing `defs.py` populates these names:

| Name | What it is |
|---|---|
| `model` | Your model, built and initialised (`nn.Module`) |
| `tokenizer` | The matching tokenizer, ready to encode/decode |
| `optimizer` | Configured from your hyperparameter choices |
| `loss_fn` | `CrossEntropyLoss(ignore_index=-100)` |
| `data_train` / `data_val` | DataLoaders over your prepared rows |
| `scheduler` | Your LR schedule, or `None` for constant |

Two switches control how much of that gets built. Both default to `True`; set
them on the module *before* you execute it:

| Switch | Set it to `False` when |
|---|---|
| `BUILD_DATA` | You only want the model and tokenizer. Skips the dataloaders — faster, and it won't fail if you've cleared the dataset cache. |
| `QUANTIZE` | You're about to load a checkpoint. Checkpoints are always saved as ordinary uncompressed weights, so a 4-bit model would mismatch on every layer. |

### Recipe 1 — load your trained model and generate text

```python
import importlib.util
import torch
from pathlib import Path

PROJECT = Path.home() / "AppData/Roaming/BYLM/projects/my-model"   # Windows
# PROJECT = Path.home() / ".BYLM/projects/my-model"                # macOS / Linux

# Import defs.py, seeding the two switches before it runs.
spec = importlib.util.spec_from_file_location("bylm_defs", PROJECT / "defs.py")
defs = importlib.util.module_from_spec(spec)
defs.BUILD_DATA = False     # just the model + tokenizer
defs.QUANTIZE   = False     # we're loading uncompressed checkpoint weights
spec.loader.exec_module(defs)

# Load the weights you trained.
ckpt = torch.load(PROJECT / "checkpoints" / "best.pth",
                  map_location="cpu", weights_only=False)
defs.model.load_state_dict(ckpt["model_state_dict"])
defs.model.eval()

# Generate. (Greedy, for brevity — add sampling to taste.)
prompt = "### Instruction:\nWrite a haiku about rain.\n\n### Response:"
ids = defs.tokenizer(prompt, return_tensors="pt").input_ids

with torch.no_grad():
    for _ in range(80):
        logits = defs.model(ids)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == defs.tokenizer.eos_token_id:
            break

print(defs.tokenizer.decode(ids[0], skip_special_tokens=True))
```

> **The prompt format matters.** If you trained on an instruction dataset, BYLM
> wrapped every row as `### Instruction:` / `### Response:`. Your prompt at
> generation time has to start the same way, or the model won't recognise what
> you're asking. For a plain-text (non-instruction) dataset, just feed it text.

### Recipe 2 — keep training it in your own loop

Leave `BUILD_DATA` at its default and you get the dataloaders too, with all the
padding and prompt masking already handled:

```python
spec = importlib.util.spec_from_file_location("bylm_defs", PROJECT / "defs.py")
defs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(defs)          # BUILD_DATA defaults to True

defs.model.train()
for batch in defs.data_train:
    logits = defs.model(batch["input_ids"])
    loss = defs.loss_fn(
        logits.reshape(-1, logits.size(-1)),
        batch["labels"].reshape(-1),
    )
    loss.backward()
    defs.optimizer.step()
    defs.optimizer.zero_grad()
    if defs.scheduler:
        defs.scheduler.step()
    print(f"loss {loss.item():.4f}")
```

Padded positions and, on instruction data, the prompt half of each example are
already set to `-100` in `labels`, so the loss only scores what should be
scored. That single detail is the difference between a model that writes and a
model that emits filler with a beautiful loss curve.

### Recipe 3 — just the weights

The Export step writes a plain `.pt` or `.safetensors` file plus a small
`.export_info.json` sidecar. Those are ordinary tensors with ordinary names —
load them however you like:

```python
from safetensors.torch import load_file
weights = load_file("best.safetensors")
```

To turn them back into a *running* model you still need the architecture, which
is what `defs.py` is for. Ship the two together.

### Things that will bite you

- **`defs.py` reads `config.json` sitting next to it.** Don't move the file out
  of its project folder on its own — copy the folder, or at minimum keep
  `config.json` and `tokenizer/` beside it.
- **Run it directly (`python defs.py`) and it does everything silently** —
  builds the model, the tokenizer and the dataloaders, prints nothing. That's
  expected. It's a definitions file, not a script.
- **`BUILD_DATA=True` needs the prepared dataset** in `datasets/`. If you
  cleared the cache, either re-run the dataset step in the app or set it to
  `False`.
- **Regenerating the architecture rewrites `defs.py`.** If you edited it by
  hand, copy it somewhere else first.

---

## Private by construction

There is no server. There is no account. There is no analytics call, no crash
reporter, no "anonymous usage statistics" checkbox that defaults to on.

The only network traffic BYLM ever makes is downloading a dataset, tokenizer or
model that you explicitly asked for from HuggingFace — and there's a global
**offline switch** that turns even that off. Your text, your model and your
checkpoints stay in a folder on your disk.

---

## Documentation

| | |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | How the app is put together — data flow, every backend module, the workflow-gating rules |
| [`docs/ui-spec.md`](docs/ui-spec.md) | Every screen, the theme tokens, navigation |

---

## Status

**v0.22.15-alpha — feature-complete.** Both paths work end to end: from-scratch
training and LoRA/QLoRA fine-tuning, Hub datasets or your own files, preprocess,
train, resume, chat, export. 682 tests passing.

Alpha means the workflow is settled and the rough edges are cosmetic, not
structural. Bug reports welcome — [open an issue](../../issues).

---

## Built with

[PyTorch](https://pytorch.org/) · [Transformers](https://huggingface.co/docs/transformers) ·
[Datasets](https://huggingface.co/docs/datasets) · [PEFT](https://huggingface.co/docs/peft) ·
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) ·
[Tokenizers](https://huggingface.co/docs/tokenizers) · [PyQt6 / QML](https://doc.qt.io/qtforpython/)

## License

[GNU GPL v3](LICENSE). You're free to use, study, change and share BYLM. If you
distribute a modified version, it has to stay free too — same license, source
included. (BYLM builds on PyQt6, which is GPL, so this is also the license the
stack requires.)

<div align="center"><br>

**If BYLM helped you build something, a ⭐ goes a long way.**

</div>
