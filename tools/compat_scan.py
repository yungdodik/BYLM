"""compat_scan — does BYLM's fine-tune path actually work on this HuggingFace model?

The wizard lets the user pick any of hundreds of Hub models. `assess_model` only
GUESSES whether each one will work (is the architecture in transformers' table,
are there weight files). This tool MEASURES it, without downloading a single set
of weights, by building a few-MB random-weight model with the same architecture
class and running it through the app's real fine-tune path.

Why no weight download: nothing being tested depends on the specific repo's
numbers -- it depends on the architecture class. `config.json` is a few KB, and
`AutoModelForCausalLM.from_config` turns it into the exact same Python class with
random weights. So hundreds of repos collapse to the few dozen distinct
`model_type`s among them, at seconds each on a CPU.

Usage:
    py -3.13 tools/compat_scan.py --limit 300              # sweep, one repo per model_type
    py -3.13 tools/compat_scan.py --repos gpt2 Qwen/Qwen3-0.6B
    py -3.13 tools/compat_scan.py --one gpt2               # single probe, JSON to stdout
    py -3.13 tools/compat_scan.py --triage compat_scan.jsonl

What this deliberately does NOT cover (see docs/model-compat-scan.md):
gated repos, trust_remote_code repos, broken or missing real weight files, real
VRAM fit, and the 4-bit/8-bit branch of block_hf.py -- that one needs a real GPU
with bitsandbytes, so it can't be reached from random CPU weights.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Every stage a probe passes through, in order. A failure records the stage it
# died in, which is most of the diagnosis: 'lora' failing is a peft
# target_modules gap, 'reload' failing is the silent-wrong-checkpoint class.
STAGES = ('config', 'build', 'tokenizer', 'defs', 'exec', 'lora', 'step',
          'fold', 'reload')

# Tiny enough to build in a second, big enough to be a real transformer.
DEPTH = 2                # layers
TARGET_HIDDEN = 256      # hidden_size to aim for; the real one is divided down to it
MAX_POS = 128
CTX = 32

# Every field measured in "number of features". These MUST all shrink by the
# SAME factor: a model's shapes are relations between them, and scaling one
# without the others is what made the first sweep look like 12 architectures were
# broken when it was this function. `rotary_dim` at 64 against a `head_dim` of 32
# is not a Qwen bug, it is an arithmetic bug here.
_DIM_FIELDS = (
    'hidden_size', 'intermediate_size', 'head_dim', 'rotary_dim',
    'qk_rope_head_dim', 'qk_nope_head_dim', 'v_head_dim',
    'kv_lora_rank', 'q_lora_rank', 'moe_intermediate_size',
    'shared_expert_intermediate_size', 'ffn_dim', 'mamba_d_state',
    'block_dim', 'block_ff_dim',
)
# COUNTS, not sizes — deliberately left alone so relations like
# `hidden_size == num_attention_heads * head_dim` and the fused-QKV layouts that
# depend on `num_key_value_heads` keep holding after the shrink.
_COUNT_CAPS = {
    'num_local_experts': 2, 'num_experts': 2, 'n_routed_experts': 2,
    'num_experts_per_tok': 1, 'num_experts_per_token': 1,
}


# ------------------------------------------------------------------
# One probe (runs in a child process -- see run_sweep)
# ------------------------------------------------------------------

def _set(cfg, key, value) -> bool:
    """Set `key` if the config both has it and allows writing it. Some configs
    expose `head_dim` as a read-only property derived from hidden_size/heads —
    those need no help, they follow the shrink on their own."""
    if not hasattr(cfg, key):
        return False
    try:
        setattr(cfg, key, value)
        return True
    except AttributeError:
        return False


def _scale_factor(cfg) -> int:
    """How much to divide every feature dimension by.

    A power of two that also divides `head_dim` exactly, so
    `hidden_size == num_attention_heads * head_dim` survives — picking a factor
    that leaves head_dim fractional is what produced the '48 vs 16' and
    '32 vs 64' shape errors in the first sweep.
    """
    hidden = int(getattr(cfg, 'hidden_size', 0) or 0)
    heads = int(getattr(cfg, 'num_attention_heads', 0) or 0)
    if hidden <= TARGET_HIDDEN or heads <= 0:
        return 1
    head_dim = int(getattr(cfg, 'head_dim', 0) or 0) or hidden // heads
    factor = 1
    while hidden // factor > TARGET_HIDDEN:
        factor *= 2
    # Step back down until it divides both cleanly.
    while factor > 1 and (head_dim % factor or hidden % factor):
        factor //= 2
    return factor


def _shrink(cfg):
    """Cut a real model's config down to a few-MB one of the same class.

    Divides every feature dimension by one common factor and leaves every COUNT
    (heads, kv-heads) alone, so the model's internal shape relations still hold.
    Only touches attributes the config already has: every architecture names its
    own fields differently and transformers maps the standard names onto them
    (GPT-2's `n_layer` via `attribute_map`), but setting a field a family
    genuinely doesn't have would invent a meaningless one.

    `vocab_size` is deliberately NOT shrunk: BYLM reads it from the tokenizer and
    the fine-tune path needs it to match the base model's embedding table. A
    150k vocab at hidden_size 256 is ~150MB of fp32 — still cheap, and honest.
    """
    depth = int(getattr(cfg, 'num_hidden_layers', 0) or 0)
    factor = _scale_factor(cfg)

    # rope_scaling can carry per-FEATURE lists (Phi-3's long_factor/short_factor
    # are head_dim/2 long), so they shrink with the dimensions, not the depth.
    scaling = getattr(cfg, 'rope_scaling', None)
    if isinstance(scaling, dict) and factor > 1:
        cfg.rope_scaling = {
            k: (v[:max(1, len(v) // factor)] if isinstance(v, list) else v)
            for k, v in scaling.items()
        }

    # Read every dimension BEFORE writing any: several of these names are
    # aliases of one another via attribute_map, and dividing an alias a second
    # time would shrink it twice.
    original = {f: getattr(cfg, f, None) for f in _DIM_FIELDS}
    for field, value in original.items():
        if isinstance(value, int) and value > 0:
            # Keep it even — rotary embeddings split their dimension in half.
            _set(cfg, field, max(2, (value // factor) & ~1))

    _set(cfg, 'num_hidden_layers', DEPTH)
    _set(cfg, 'max_position_embeddings', MAX_POS)
    for key, cap in _COUNT_CAPS.items():
        if getattr(cfg, key, None):
            _set(cfg, key, cap)

    # Per-layer LISTS: one entry per layer (which attention flavour that layer
    # uses), so they have to be cut to the new depth or the config self-check
    # rejects it. Length-matched against the ORIGINAL depth so an unrelated list
    # that happens to be short is left alone.
    if depth:
        for field, value in vars(cfg).copy().items():
            if isinstance(value, list) and len(value) == depth:
                _set(cfg, field, value[:DEPTH])
    # gpt_neo is the exception: its per-layer list is a read-only property
    # expanded from a run-length encoding, so the count has to be edited there.
    types = getattr(cfg, 'attention_types', None)
    if isinstance(types, list) and types and isinstance(types[0], list):
        _set(cfg, 'attention_types', [[types[0][0], DEPTH // len(types[0][0])]])

    cfg.use_cache = True
    return cfg


def _write_project(project_dir: Path, snapshot_dir: Path, repo_id: str, cfg,
                   quant: str = 'none'):
    """The three things on disk that a real BYLM project has and defs.py reads:
    config.json, a `tokenizer/` with metadata.json, and a saved dataset.

    The architecture numbers are taken from the SHRUNK config rather than
    hard-coded, so they stay consistent with the weights on disk and pass
    `validate_config`'s d_model-divisible-by-n_heads check.
    """
    heads = int(getattr(cfg, 'num_attention_heads', 0) or 2)
    hidden = int(getattr(cfg, 'hidden_size', 0) or 0) or heads * 2
    (project_dir / 'config.json').write_text(json.dumps({
        'model_config': {
            'arch_type': 'gpt2',
            'base_source': 'hf',
            'base_model_name': repo_id,
            'base_snapshot_dir': str(snapshot_dir),
            'vocab_size': int(getattr(cfg, 'vocab_size', 0) or 0),
            'n_layers': DEPTH,
            'd_model': hidden - (hidden % heads),
            'n_heads': heads,
            'context_window': CTX,
            'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0},
        },
        'hyperparameters': {
            'batch_size': 2, 'learning_rate': 1e-3, 'optimizer': 'adamw',
            'quantization': quant, 'gradient_checkpointing': False,
            'use_validation': False, 'num_epochs': 1, 'seed': 0,
        },
    }, indent=2))


def probe_one(repo_id: str, quant: str = 'none') -> dict:
    """Run `repo_id`'s architecture through BYLM's real fine-tune path.

    `quant` of '4bit'/'8bit' exercises the bitsandbytes branch of block_hf.py,
    which needs a real GPU. Random weights are fine for it: bitsandbytes
    quantizes whatever `from_pretrained` finds on disk, and it has no opinion
    about whether those numbers were trained.

    Returns {repo, model_type, status: ok|fail, stage, error, traceback}. Never
    raises -- a failure IS the result we came for.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    import backend.architecture_builder as architecture_builder
    from backend import hf_mode, model_loader
    from backend.project import Project

    result = {'repo': repo_id, 'model_type': '', 'status': 'fail',
              'stage': STAGES[0], 'error': '', 'traceback': '', 'quant': quant}
    tmp = Path(tempfile.mkdtemp(prefix='bylm_compat_'))
    try:
        # --- config: a few KB over the network, no weights ---
        with hf_mode.online():
            cfg = AutoConfig.from_pretrained(repo_id)
        result['model_type'] = getattr(cfg, 'model_type', '') or ''

        # --- build: random weights of the exact same class ---
        result['stage'] = 'build'
        snapshot = tmp / 'snapshot'
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(_shrink(cfg)).save_pretrained(snapshot)

        # --- tokenizer: the repo's real one, saved where defs.py looks ---
        result['stage'] = 'tokenizer'
        project_dir = tmp / 'project'
        tok_dir = project_dir / 'tokenizer'
        tok_dir.mkdir(parents=True)
        with hf_mode.online():
            AutoTokenizer.from_pretrained(repo_id).save_pretrained(tok_dir)
        (tok_dir / 'metadata.json').write_text(json.dumps({
            'source': 'pretrained', 'model_name': repo_id,
            'vocab_size': int(getattr(cfg, 'vocab_size', 0)),
        }))

        import datasets
        ds_dir = project_dir / 'datasets' / 'tiny'
        datasets.Dataset.from_dict({
            'text': ['The cat sat on the mat.', 'Hello world, this is a test.',
                     'BYLM fine-tunes models locally.', 'Short.'],
        }).save_to_disk(str(ds_dir))

        # --- defs: the app's OWN generator, never a reimplementation ---
        result['stage'] = 'defs'
        _write_project(project_dir, snapshot, repo_id, cfg, quant)
        architecture_builder.generate_model_file(
            json.loads((project_dir / 'config.json').read_text())['model_config'],
            str(project_dir))

        # --- exec: import it, dataloaders and all (tests _collate too) ---
        result['stage'] = 'exec'
        project = Project(str(project_dir))
        defs = model_loader.exec_defs(project, build_data=True,
                                      module_name='bylm_compat_defs')

        # --- lora: did peft actually attach anything? ---
        result['stage'] = 'lora'
        trainable = [p for p in defs.model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(
                "LoRA attached no trainable adapters, so training would run "
                "forever and change nothing.")
        result['trainable_params'] = sum(p.numel() for p in trainable)

        # peft initialises lora_B to ZERO, so a fresh adapter is a mathematical
        # no-op and two steps on four toy sentences barely move it. That made
        # the fold/reload stage blind to the worst possible bug: a save path
        # that DROPS the adapters looked identical to one that keeps them, and
        # a real 4-bit fine-tune was silently saving the untrained base model.
        # Give the adapters a delta big enough that discarding them shows up.
        seeded = 0
        for name, param in defs.model.named_parameters():
            if 'lora_B' in name:
                with torch.no_grad():
                    param.normal_(0, 0.05)
                seeded += 1
        if not seeded:
            raise RuntimeError("no lora_B parameters found to seed; the "
                               "fold/reload check would prove nothing.")
        result['seeded_adapters'] = seeded

        # --- step: two real optimizer steps through the app's own loss ---
        result['stage'] = 'step'
        defs.model.train()
        # A quantized base is loaded with device_map={'': 0}, so it lives on the
        # GPU while the dataloader still yields CPU tensors. ModelTrainer moves
        # the batch itself; this loop has to do the same or die on a device
        # mismatch that says nothing about the architecture.
        device = next(defs.model.parameters()).device
        losses = []
        for batch, _ in zip(defs.data_train, range(2)):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = defs.model(input_ids=batch['input_ids'])
            loss = defs.loss_fn(logits.reshape(-1, logits.size(-1)),
                                batch['labels'].reshape(-1))
            loss.backward()
            defs.optimizer.step()
            defs.optimizer.zero_grad()
            losses.append(float(loss.detach()))
        if not losses:
            raise RuntimeError("The dataloader yielded no batches.")
        if any(l != l for l in losses):          # NaN
            raise RuntimeError(f"Loss was NaN on the first steps: {losses}")
        result['losses'] = losses

        # --- fold + reload: THE contract. A LoRA checkpoint must load into a
        # plain model and compute the same numbers (see tests/test_lora.py).
        # This is the only stage that catches the silent-wrong class of bug,
        # where a checkpoint loads without complaint and emits gibberish. ---
        result['stage'] = 'fold'
        state = defs.model.plain_state_dict()
        if not state:
            raise RuntimeError("plain_state_dict() returned no weights at all.")
        defs.model.eval()
        probe_ids = torch.randint(0, max(2, int(getattr(cfg, 'vocab_size', 2))), (1, 8))
        with torch.no_grad():
            before = defs.model(input_ids=probe_ids.to(device)).float().cpu()

        # The reload target is an ORDINARY model: exec_defs(build_data=False)
        # turns QUANTIZE off, the same thing Inference and Export get. This
        # used to rewrite the config here instead, which quietly routed around
        # the app bug where Inference DID rebuild quantized and every layer came
        # back a shape mismatch. Let the app's own path do it, so the probe
        # tests that path rather than substituting for it.
        result['stage'] = 'reload'
        fresh = model_loader.exec_defs(project, build_data=False,
                                      module_name='bylm_compat_reload')
        model_loader.load_plain_state_dict(fresh.model, state)
        fresh.model.eval()
        with torch.no_grad():
            after = fresh.model(input_ids=probe_ids).float().cpu()
        gap = float((before - after).abs().max())
        scale = max(float(before.abs().max()), 1e-6)
        result['reload_max_diff'] = gap
        result['reload_rel_diff'] = gap / scale
        # Cosine, because a quantized forward computes in bf16/fp16 while the
        # reloaded one is fp32. That rounding moves every logit a little, so a
        # max-difference test cannot separate "same function, rounded" from
        # "different function" -- measured, the two overlap completely.
        # Direction survives rounding and does NOT survive a transposed or
        # mis-keyed weight, which is the silent-gibberish class this stage
        # exists to catch. Sampling only reads the ORDER of the logits anyway.
        cos = float(torch.nn.functional.cosine_similarity(
            before.reshape(1, -1), after.reshape(1, -1)).item())
        result['reload_cosine'] = cos
        if quant == 'none':
            if gap > 1e-3:
                raise RuntimeError(
                    f"A reloaded checkpoint computes DIFFERENT numbers (max "
                    f"difference {gap:.4g}). The saved file would generate "
                    f"gibberish.")
        # 0.995 is measured, not picked: across 66 architectures the cosines
        # form one dense population from 0.9969 to 1.0 (no internal gap wider
        # than 0.0013) plus two far-out failures. 0.995 sits in the 0.0086-wide
        # void between them. Anything tighter cuts the noise band in half and
        # fails architectures for rounding.
        elif cos < 0.995:
            raise RuntimeError(
                f"A reloaded checkpoint computes DIFFERENT numbers (cosine "
                f"{cos:.5f}, max difference {gap:.4g} = {gap / scale:.2%} of the "
                f"logit range). The saved file would generate gibberish.")

        result['status'] = 'ok'
        result['stage'] = ''
    except BaseException as e:                   # noqa: BLE001 - report, never raise
        result['error'] = f"{type(e).__name__}: {e}"
        result['traceback'] = traceback.format_exc()
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return result


# ------------------------------------------------------------------
# The sweep (parent process)
# ------------------------------------------------------------------

# Repos that exist only to be tiny fixtures for somebody's CI. Usable as a last
# resort, but never preferred: the first sweep tested `llama` through
# `hmellor/tiny-random-LlamaForCausalLM`, whose generation_config is broken
# (`pad_token_id: -1`), and so learned nothing about llama at all.
_STUB_NAME = re.compile(r'tiny[-_]|[-_]tiny|internal-testing|/test', re.I)


def candidates(limit: int) -> tuple:
    """One representative repo per distinct model_type among the Hub's most
    downloaded text-generation models, plus the reason `assess_model` already
    rejects the others -- so the sweep only spends time on models the app claims
    it supports.

    Results arrive sorted by downloads, so the first supported repo of each
    architecture is also the most used one. A CI-fixture repo is only taken if
    nothing else of that architecture is available.
    """
    from backend.pretrained_manager import search_models

    best, fallback, skipped = {}, {}, []
    for m in search_models('', limit=limit):
        kind = (m['description'].split(' · ')[0] or '').strip()
        if not m['supported']:
            skipped.append({'repo': m['id'], 'model_type': kind,
                            'status': 'skipped', 'stage': 'assess',
                            'error': m['reason'], 'traceback': ''})
            continue
        target = fallback if _STUB_NAME.search(m['id']) else best
        target.setdefault(kind, m['id'])

    picked = list(best.values())
    picked += [repo for kind, repo in fallback.items() if kind not in best]
    return picked, skipped


def _abort(message: str) -> int:
    print(f"compat_scan: {message}", file=sys.stderr)
    return 2


def run_sweep(repos: list, out: Path, timeout: int, extra: list,
              quant: str = 'none') -> None:
    """One child process per repo, so a segfault or a CUDA death takes down that
    probe and not the whole sweep. Results append to a JSONL as they land, so an
    interrupted sweep keeps everything it already learned."""
    with out.open('a', encoding='utf-8') as fh:
        for record in extra:
            fh.write(json.dumps(record) + '\n')
        for i, repo in enumerate(repos, 1):
            print(f"[{i}/{len(repos)}] {repo}", flush=True)
            try:
                proc = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), '--one', repo,
                     '--quant', quant],
                    capture_output=True, text=True, timeout=timeout)
                line = next((l for l in reversed(proc.stdout.splitlines())
                             if l.startswith('{')), '')
                record = json.loads(line) if line else {
                    'repo': repo, 'model_type': '', 'status': 'fail',
                    'stage': 'crash', 'error': f'exit {proc.returncode}',
                    'traceback': proc.stderr[-4000:]}
            except subprocess.TimeoutExpired:
                record = {'repo': repo, 'model_type': '', 'status': 'fail',
                          'stage': 'timeout',
                          'error': f'no result after {timeout}s', 'traceback': ''}
            fh.write(json.dumps(record) + '\n')
            fh.flush()
            print(f"    {record['status']}"
                  + (f" at {record['stage']}: {record['error'][:120]}"
                     if record['status'] != 'ok' else ''), flush=True)


# ------------------------------------------------------------------
# Triage
# ------------------------------------------------------------------

_NOISE = [
    (re.compile(r'0x[0-9a-fA-F]+'), '0xADDR'),
    (re.compile(r'\b\d+\b'), 'N'),
    (re.compile(r'File "[^"]+"'), 'File "F"'),
    (re.compile(r"'[^']{40,}'"), "'...'"),
]


def signature(record: dict) -> str:
    """Collapse a traceback to the shape of the failure, so the same bug hit by
    twelve architectures groups into one thing to look at."""
    text = record.get('traceback') or record.get('error') or ''
    tail = '\n'.join(text.strip().splitlines()[-6:])
    for pattern, replacement in _NOISE:
        tail = pattern.sub(replacement, tail)
    return f"{record.get('stage')}|{tail}"


def triage(path: Path) -> None:
    """Group the failures and print ONE ready-to-paste prompt per distinct
    signature. Deliberately does not call a model itself: the point is to hand a
    handful of unique failures to an agent that can read block_hf.py alongside
    them, not to spend a request per model."""
    records = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    by_status = Counter(r['status'] for r in records)
    groups = defaultdict(list)
    for r in records:
        if r['status'] == 'fail':
            groups[signature(r)].append(r)

    print(f"{len(records)} probes: " + ', '.join(f"{v} {k}" for k, v in by_status.items()))
    print(f"{len(groups)} distinct failure signatures\n")
    for n, (_, hits) in enumerate(
            sorted(groups.items(), key=lambda kv: -len(kv[1])), 1):
        first = hits[0]
        types = sorted({h['model_type'] or '?' for h in hits})
        print(f"--- #{n}: {len(hits)} model(s), stage '{first['stage']}' ---")
        print(f"architectures: {', '.join(types)}")
        print(f"example      : {first['repo']}")
        print(f"error        : {first['error']}")
        print("ask an agent :")
        print(f"  Read backend/templates/block_hf.py and the transformers modeling file for "
              f"model_type '{types[0]}'. BYLM's fine-tune path fails at stage "
              f"'{first['stage']}' for {len(hits)} architecture(s) ({', '.join(types)}) "
              f"with:\n\n{(first['traceback'] or first['error'])[-1500:]}\n\n"
              f"  Give the root cause, whether BYLM can fix it or must reject these models "
              f"in assess_model, and the smallest patch if it can.\n")

    ok_types = sorted({r['model_type'] for r in records if r['status'] == 'ok' and r['model_type']})
    print(f"verified working model_types ({len(ok_types)}): {', '.join(ok_types)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--one', metavar='REPO',
                    help='probe a single repo and print one JSON line (child mode)')
    ap.add_argument('--repos', nargs='+', metavar='REPO',
                    help='probe these repos instead of searching the Hub')
    ap.add_argument('--limit', type=int, default=200,
                    help='how many Hub models to search through (default 200)')
    ap.add_argument('--out', type=Path, default=Path('compat_scan.jsonl'),
                    help='JSONL to append results to')
    ap.add_argument('--timeout', type=int, default=180,
                    help='seconds before a single probe is given up on. A probe '
                         'this size takes ~20s; nothing legitimate takes 3 minutes, '
                         'and a generous timeout just makes one hang cost the sweep '
                         'ten of them.')
    ap.add_argument('--triage', type=Path, metavar='JSONL',
                    help='group an existing results file by failure signature')
    ap.add_argument('--quant', choices=('none', '4bit', '8bit'), default='none',
                    help="exercise the bitsandbytes branch of block_hf.py. "
                         "Needs a real GPU -- block_hf.py silently falls back to "
                         "full size without one, which would report a pass that "
                         "tested nothing.")
    args = ap.parse_args()

    if args.triage:
        triage(args.triage)
        return 0
    if args.quant != 'none':
        # block_hf.py PRINTS a notice and loads at full size when either is
        # missing. Refuse instead: a green sweep that quietly tested the
        # unquantized path is worse than no sweep.
        import torch
        if not torch.cuda.is_available():
            return _abort(f"--quant {args.quant} needs a CUDA GPU; "
                          "block_hf.py would silently load at full size.")
        try:
            import bitsandbytes  # noqa: F401
        except Exception as e:
            return _abort(f"--quant {args.quant} needs bitsandbytes ({e}).")

    if args.one:
        record = probe_one(args.one, args.quant)
        print(json.dumps(record))
        return 0 if record['status'] == 'ok' else 1

    if args.repos:
        repos, skipped = args.repos, []
    else:
        repos, skipped = candidates(args.limit)
        print(f"{len(repos)} architectures to probe, "
              f"{len(skipped)} repos already rejected by assess_model")
    run_sweep(repos, args.out, args.timeout, skipped, args.quant)
    print(f"\nwrote {args.out}. Now: py -3.13 tools/compat_scan.py --triage {args.out}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
