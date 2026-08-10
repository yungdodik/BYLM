# Architecture Reference

Component-by-component reference for `backend/`, plus the Qt-free rule modules
in `ui/bridge/`. The UI layer is documented in [ui-spec.md](ui-spec.md).

Back to [CLAUDE.md](../CLAUDE.md).

**`backend/__init__.py` and `ui/bridge/__init__.py` are deliberately empty** —
no re-exports. Import the submodule you want. Re-exporting made `import backend`
drag in torch, and made importing a Qt-free rule module drag in PyQt6.

---

## Data flow

Create Project → Choose Dataset → Preprocess → Choose Tokenizer → Define
Architecture → Set Hyperparameters → Train → Export / Run Inference.

Dataset: download (HuggingFace or a direct-text fetch for script-only sets like
`tiny_shakespeare`) or read the user's own files → global cache → preprocess →
saved into `<project>/datasets/preprocessed_data`.

Model: architecture config → `architecture_builder.generate_model_file` writes
`defs.py` → training loads it and writes `checkpoints/<epoch>.pth`.

**Project layout on disk:**
```
project_name/
├── config.json                     # all project settings (dataset_name, model_config, hyperparameters, ...)
├── defs.py                         # generated model/tokenizer/optimizer/dataloader definitions
├── datasets/preprocessed_data/     # the prepared rows (Project.PREPARED_DIRNAME)
├── tokenizer/                      # trained/loaded tokenizer + metadata.json
├── checkpoints/                    # training checkpoints (1.pth, 2.pth, ..., best.pth)
└── logs/
```

---

## Core components

### Project — `backend/project.py`
```python
PREPARED_DIRNAME = 'preprocessed_data'
def preprocess_fingerprint(cfg: dict) -> dict     # module-level

class Project:
    def __init__(self, path: str | Path)
    # paths (no I/O): config_file, defs_file, datasets_dir, prepared_dataset_dir,
    #                 tokenizer_dir, tokenizer_meta, checkpoints_dir, logs_dir, exports_dir
    def read_config(self) -> dict          # missing/corrupt file -> {}
    def write_config(self, cfg: dict)      # full overwrite
    def update_config(self, updates: dict) -> dict   # read, merge, write, return
    def numbered_checkpoints(self) -> list[Path]      # sorted ascending, excludes best.pth
    def latest_checkpoint(self) -> Path | None         # ignores best.pth (resume/retrain path)
    def best_checkpoint(self) -> Path | None
    def preferred_checkpoint(self) -> Path | None      # best.pth else latest_checkpoint()
    def all_checkpoints(self) -> list[Path]
    def has_checkpoint(self) -> bool
    def epochs_completed(self) -> int
    def tokenizer_metadata(self) -> dict   # missing/corrupt file -> {}
    def vocab_size(self) -> int | None
    # dataset identity, read off config.json (every one defaults, no migration):
    def dataset_source(self) -> str        # 'hub' | 'local'; missing reads as 'hub'
    def dataset_path(self) -> str
    def dataset_columns(self) -> dict | None
    def preprocess_methods(self) -> list
    def preprocess_regex(self) -> str
    def dataset_is_prepared(self) -> bool  # THE validity rule (see gating below)
    def exists(self) -> bool
    def workflow_state(self) -> dict

def has_usable_weights(state: dict) -> bool   # module-level, takes the state dict
def run_outcome(state: dict) -> str           # 'none'|'completed'|'stopped'|'paused'
```
The single owner of a project folder: every path, the one config.json
reader/writer, the one checkpoint-selection policy — and now what a
`workflow_state()` *means*. `has_usable_weights` (checkpoint + architecture +
tokenizer) is what both Inference's model list and the wizard's own-model picker
mean by "a model you can load". `run_outcome` never returns `'completed'` for
weights with no recorded status — a run killed at epoch 3 leaves a checkpoint
too. Both take the state **dict**, not a `Project`, so a caller holding one
doesn't pay for a second disk read, and both are testable on plain data.

### ProjectManager — `backend/project_manager.py`
```python
class ProjectManager:
    def create_project(self, project_name: str) -> str
    def save_project_config(self, project_dir: str, config: dict)
    def list_projects(self) -> dict
    def delete_project(self, project_name: str, confirm: bool = True) -> bool
    def rename_project(self, old_name: str, new_name: str) -> str
    def validate_project_name(self, name: str) -> tuple[bool, str]

def validate_project_name(name: str) -> tuple[bool, str]   # module-level; the method forwards
```

### prepared_dataset — `backend/prepared_dataset.py`
```python
@dataclass(frozen=True)
class Source:                    # name, path, columns, is_local
    @classmethod
    def from_config(cls, cfg: dict) -> 'Source'

# where this project's rows are, and whether they still count
def directory(project) -> Path       # prepared_dataset_dir, else the one legacy folder in datasets/
def is_ready(project) -> bool        # == Project.dataset_is_prepared()
def load(project)                    # the training split, as a Dataset
def texts(project) -> Iterator[str]  # every non-blank row — what tokenizer training reads
def save(dataset, project) -> Path
def first_split(dataset)

# what a source holds
def local_choice(result, choice=None)
def local_rows(path, choice=None)
def rows(source: Source, manager=None)                  # THE routing point
def preview(source: Source, num_samples=5, manager=None) -> list
def samples(dataset, num_samples=5) -> list

# building it
def prepare(project, source, methods, regex='', progress=None, manager=None) -> tuple
```
**The front door for "a dataset ready to train on."** That idea used to be
assembled by six places and owned by none, with the project's dataset folder
located four different ways. `local_dataset`, `DatasetManager`,
`dataset_preprocessor` and `Project` are ingredients *behind* this door, not
four things a caller picks between: a caller names a `Source` and asks.

- **Routing is one branch**, `Source.is_local`, inside `rows()` — not
  `if source_path:` repeated per function. `is_local` is its own field rather
  than "is `path` set", so a Hub pick following a local one can't be read as
  local because a stale path is lying around.
- **One preview implementation** for all three cases, round-robin over
  `(label, dataset)` pairs, so a folder shows one row per *file* rather than the
  first N rows of whichever file sorts first. A preview never raises — it comes
  back as a single `{'error': ...}` row.
- `save()` clears its own folder first: `save_to_disk` into a populated
  directory leaves the previous save's orphan shards. It does **not** clear the
  whole of `datasets/` — nothing requires that folder to hold exactly one entry.
- `prepare()` writes the provenance stamp `workflow_state()` re-gates on, and
  detects `instruct_format` on the SAVED text (so it degrades exactly the way
  `_collate`'s own marker test would).
- No module-level import of `dataset_manager` — that module holds thin wrappers
  pointing back here, so the Hub half is fetched inside `rows()`.

### DatasetManager — `backend/dataset_manager.py`
```python
class DatasetManager:
    DIRECT_TEXT_DATASETS: dict           # loading-script sets fetched as raw text
    def get_available_datasets(self) -> dict
    def get_dataset_info(self, dataset_name: str) -> dict   # catalog entry by key
    def resolve(self, dataset_name, source_path=None, choice: dict = None)
    def check_dataset_downloaded(self, dataset_name: str) -> bool
    def download_dataset(self, dataset_name, config=None, project_path=None,
                         progress_callback=None, force_redownload=False,
                         source_path=None, choice: dict = None)
    def check_dataset_exists(self, huggingface_id: str, config: str = None) -> bool
    def load_dataset_from_cache(self, huggingface_id, config=None, choice=None)
    # compatibility wrappers onto prepared_dataset (new code calls it directly):
    def preprocess_and_save(self, dataset_name, methods, project_path,
                            progress_callback=None, regex='', source_path=None, choice=None)
    def preview_dataset(self, dataset_name='', num_samples=5, source_path=None, choice=None)
```
**The Hub half only**: the curated catalog, the download, the global cache.
Catalog (`get_available_datasets`): `wikitext-2`, `wikitext-103`,
`tiny_shakespeare`, `alpaca`, `dolly`, `oasst1`. `datasets>=4.0` dropped
loading-script support, so the catalog is limited to Parquet/standard-format
sets; `tiny_shakespeare` is fetched via a direct text download instead.

`resolve` is the one place the catalog-key → huggingface_id/config →
`load_dataset_from_cache` chain lives. A `source_path` is handed straight to
`prepared_dataset.rows` and provably never reaches `_resolve_id` /
`split_dataset_id` / `load_dataset`. Every cache read runs under
`hf_mode.offline()` and every download under `hf_mode.online()`.

Deleted (no callers): `get_dataset_stats` (returned `total_samples` while every
reader wanted `num_samples`), `validate_dataset_for_training` (a 1000-sample
minimum that would have refused small personal datasets), `_offline`,
`get_preprocessing_options`, `save_preprocessed_to_project`,
`load_preprocessed_from_project`.

### local_dataset — `backend/local_dataset.py`
```python
def list_files(path) -> list                     # recursive, sorted, skips dotfiles/junk
def load_local_dataset(path, progress=None) -> LocalLoadResult
    # .dataset .n_files .n_rows .total_bytes .failures .encoding_notes
    # .columns .mixed_headers
```
The whole local-file path, HuggingFace-free: folder walk, per-format readers
for `.txt` `.md` `.csv` `.tsv` `.xlsx` `.json` `.jsonl`, encoding detection
(`utf-8`/`utf-8-sig` first, then `charset_normalizer`, never
`errors='replace'`), and the greedy paragraph-packing splitter for plain text
(`ROW_BUDGET_CHARS = 1024`, a named module constant — the first knob anyone
tuning row size reaches for). Structured rows (CSV/XLSX/JSON/JSONL) are never
re-split, only hard-split if they exceed the same budget. Rows are always
built through `Dataset.from_generator`, never a materialised Python list — the
one thing that would crash the app on a large folder. One bad file is skipped
and named in `failures`, never fatal; every file starting a new row keeps a
folder's files from bleeding into each other mid-row.

### dataset_preprocessor — `backend/dataset_preprocessor.py`
```python
PREPROCESS_OPTIONS: list[dict]     # the menu; declaration order IS pipeline order
RESPONSE_MARKER = '### Response:'
_METHODS: dict[str, Callable]      # name -> function, the ONLY dispatch table

def is_text(feature) -> bool                      # moved here from dataset_search
def has_text(value) -> bool
def format_instruct(instruction, context='', answer='') -> str
def choose_columns(columns, size) -> dict         # size is a column-size callable
def guess_columns(features_or_dataset) -> dict
def ensure_text_column(dataset, choice: dict = None)   # guesses iff choice is None
def get_preprocessing_options() -> list[dict]
def preprocess_dataset(dataset, methods, project_path, progress_callback=None, regex='')
def preview_preprocessing(text: str, methods: list, regex: str = '') -> dict
# the operations themselves, plain functions: lowercase, remove_matches,
# strip_html, strip_control_chars, normalize_unicode, tidy_whitespace,
# remove_urls, remove_duplicates, drop_empty_rows
```
**Not a class.** `DatasetPreprocessor` was stateless and its methods were only
ever reached by `getattr(self, name)`, so it is module functions plus `_METHODS`.
That dict stays: a saved project stores operation *names* as strings, so the
lookup by string has to live somewhere, and this is that somewhere.

`PREPROCESS_OPTIONS` holds the **eight** operations the user can pick, each
`{'name', 'kind', 'label', 'default'}` with `kind` either `'clean'` (dispatched
through `.map`) or `'filter'` (through `.filter`) — the shape
`preprocess_dataset`'s loop branches on. Cleaners: `remove_matches` (a user
regex, `re.MULTILINE`, deletes the match and never drops the row), `strip_html`,
`strip_control_chars`, `normalize_unicode` (NFC), `tidy_whitespace` (collapses
spaces/tabs within a line, never touches a `\n`), `remove_urls`, `lowercase`.
Filter: `remove_duplicates`. The ninth, `drop_empty_rows`, is in `_METHODS` but
**never in the menu** — it always runs, forced last, as a correctness guard (an
empty row survives to training as an all-`[PAD]` row, the `_collate` NaN case).

`choose_columns` is ONE rule serving both the pre-download name-only guess and
the post-parse guess; it takes a column-size callable so the thresholds never
cross a module boundary. `is_text` lives here (not in `dataset_search`) so the
preprocessing path can import it at module level instead of inside a function to
dodge a cycle.

Deleted: `normalize_whitespace`, `remove_special_characters`, `remove_comments`,
`normalize_indentation`, `filter_by_length`, `_get_default_options`, the `code`
option set and the `dataset_type` argument to `get_preprocessing_options`.

### dataset_choice — `backend/dataset_choice.py`
```python
def human_bytes(n) -> str
def guess_from_names(text_columns, samples) -> dict
def guess_from_parse(result) -> dict
def local_columns(result)
def column_options(columns, samples, choice) -> list
def build_choice(mode, columns=(), prompt='', context='', answer='') -> dict
def block_reason(result, choice, ready=True)      # NOT_READY, a notice, or None
def summary_line(result) -> str
def notices(result, error='', path='', choice=None, methods=()) -> list
def filter_note(methods, result) -> str
HUNDRED_MB, NOT_READY
```
The "which columns, and may we advance" rules, lifted out of `NewProjectVM`:
guessing the text columns, refusing a folder, and writing the summary/notice
lines. Plain functions over plain data — no Qt, no event loop, no temp project,
so `tests/test_dataset_choice.py` checks refusals, thresholds and notice
*ordering* directly. The VM keeps the properties, the off-thread parse and the
signal, and forwards. `DatasetStep.qml` never builds the column-choice dict in
JavaScript: it reports its widget state to `applyColumnChoice()` and the backend
enforces "no third format".

### TokenizerManager — `backend/tokenizer_manager.py`
```python
def get_available_tokenizer_types() -> dict   # bpe, wordpiece, unigram, sentencepiece
def get_available_pretrained() -> dict          # GPT-2, BERT, T5
def train_tokenizer(tokenizer_type, project_path, vocab_size, ...)
def load_pretrained_tokenizer(model_name, project_path, ...)
def load_tokenizer_from_project(project_path: str)
def preview_tokenization(project_path: str, text: str) -> dict
def validate_tokenizer(project_path: str, sample_texts: list) -> dict
def get_tokenizer_info(project_path: str) -> dict | None
def tokenizer_display_name(project_path: str) -> str
```
Module functions, no class. Heavy imports (`tokenizers`/`transformers`) are
deferred to first use, so listing types works even when those packages are
missing; `train_tokenizer` raises a plain `ImportError` with an install hint if
they're absent, and reads its corpus through `prepared_dataset.texts`.

### architecture_builder — `backend/architecture_builder.py`
```python
ARCHITECTURES, SIZE_PRESETS: dict
def get_available_architectures() -> dict
def get_size_presets() -> dict
def validate_config(config: dict) -> tuple[bool, list]
def generate_model_file(config: dict, project_path: str) -> str
```
Module functions, no class. The four one-line hops into `estimates`
(`estimate_parameters`, `estimate_model_size`, `check_dataset_compatibility`)
and the dead `estimate_memory_gb` are deleted — callers name `estimates`
directly.

`vocab_size` is never set in the architecture dialog — it's read from the
project tokenizer's `metadata.json` at save time and passed separately to
`generate_model_file`; the step is only reachable after a tokenizer exists
(workflow gating). `generate_model_file` assembles `defs.py` from a shared
head, ONE of three model blocks chosen by `model_config['base_source']`, and
a shared tail — see [Fine-tuning](#fine-tuning-lora--qlora) below.

### estimates — `backend/estimates.py`
```python
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_EPOCHS = 10
def estimate_parameters(config: dict) -> int
def estimate_model_size(config: dict) -> dict
def format_param_count(config: dict) -> str
def check_dataset_compatibility(model_params, dataset_size) -> dict   # Chinchilla: 20 tokens/param
def estimate_memory(model_config, hyperparams, caps: dict = None) -> dict
    # {'model_weights_gb', 'gradients_gb', 'optimizer_states_gb',
    #  'activations_gb', 'batch_data_gb', 'total_gb', 'recommended_gpu_vram_gb'}
```
The one home for params/memory/dataset-fit math — pure arithmetic, no torch, so
it runs on the UI thread. Frozen (LoRA) parameters cost neither gradient nor
optimizer state; counting them all overstated a LoRA run by ~7x. `caps` is a
probe result the CALLER already ran: probing here would initialise CUDA on
whatever thread asked for an estimate, and estimates are recomputed on every
keystroke. With no probe result, it assumes fp32 — over-stating memory, which is
the safe direction. There is no training-time estimate (deleted in v0.22.6: it
guessed a hardcoded 100 samples/sec).

### hyperparameter_manager — `backend/hyperparameter_manager.py`
```python
OPTIMIZER_OPTIONS, SCHEDULER_OPTIONS, QUANTIZATION_OPTIONS, PRECISION_OPTIONS
def get_optimizer_options() -> dict         # AdamW, Adam, SGD, Adagrad
def get_scheduler_options() -> dict          # constant, linear, cosine, step
def get_quantization_options() -> dict       # none, 8bit, 4bit
def get_precision_options() -> dict          # auto, fp32, fp16, bf16
def get_default_hyperparameters(model_size='small', dataset_size=100000) -> dict
def validate_hyperparameters(hyperparams: dict, model_config: dict) -> tuple[bool, list]
```
Module functions, no class. `estimate_memory_requirements` is deleted — it only
forwarded to `estimates.estimate_memory`, which callers now call directly.

### context_window — `backend/context_window.py`
```python
def measure_max_tokens(project_path: str, cap: int = 10_000) -> dict
    # {'max_tokens','scanned','total_rows','capped'} or {'error': '<sentence>'}; never raises
def suggest_window(max_tokens: int, max_context: int | None = None) -> dict
```
Two pure functions. `measure_max_tokens` reads the rows through
`prepared_dataset` and tokenizes them with the project's own tokenizer; it no
longer hardcodes the dataset folder name.

### ModelTrainer — `backend/model_trainer.py`
```python
class ModelTrainer:
    def __init__(self, project_path: str, config: dict)
    def setup_training(self) -> bool
    def train(self, resume_from_checkpoint=None, progress_callback=None, stop_event=None)
    def train_epoch(self, epoch: int, ...) -> dict
    def evaluate(self, eval_dataloader=None) -> float
    def save_checkpoint(self, epoch, step, loss, is_best=False)
    def load_checkpoint(self, checkpoint_path: str) -> dict
    def should_stop_training(self, stop_event, current_loss: float) -> bool
    def release(self)   # frees VRAM; called in a finally on every exit path
    # LoRA: _plain_state_dict / _adapter_state_dict / _load_adapter_state_dict
```
Checkpoint dict: `epoch`, `global_step`, `model_state_dict`,
`adapter_state_dict` (LoRA runs only), `optimizer_state_dict`,
`scheduler_state_dict`, `loss`, `rng_state`, `cuda_rng_state`.
`_gpu_memory_label` shells out to `nvidia-smi` (throttled, falls back to
`torch.cuda.mem_get_info`) because WDDM under-reports VRAM use. It loads
checkpoints through `model_loader.load_plain_state_dict`; the private
`_load_plain_state_dict` copy is deleted.

### model_exporter — `backend/model_exporter.py`
```python
FORMATS: dict
def get_available_formats() -> dict   # filters by installed deps
def get_checkpoints(project_path: str) -> list
def export(checkpoint_path, output_dir, fmt, model_config=None, progress_callback=None) -> str
```
Module functions, no class. Formats: `pytorch` (`.pt`, always available) and
`safetensors` (needs the `safetensors` package). ONNX was removed in v0.8.0 — it
was never in `requirements.txt`, so it silently never appeared, and its export
path used `strict=False`.

### text_generator — `backend/text_generator.py`
```python
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 64,
             temperature: float = 0.8, top_k: int = 40,
             ctx_len: int | None = None, device=None,
             stop_event=None, on_token=None, use_cache: bool = True) -> str
```
Temperature/top-k sampling, greedy at `temperature <= 0`. Stops on the
end-of-text token, the token budget, or `stop_event`. `use_cache=True` reuses
the KV cache instead of re-reading the whole sequence each step; the cache
keyword differs between our models and a HuggingFace wrapper
(`past_key_values`), so it is detected by inspecting the forward signature, and
a model that supports neither falls back to the O(n²) path automatically.
Streams by decoding the whole continuation each step and emitting only the
new suffix (decoding one id at a time splits multi-token words).

### model_loader — `backend/model_loader.py`
```python
def resolve_device(setting: str = 'auto') -> torch.device
def exec_defs(project, *, build_data=False, module_name='bylm_defs') -> ModuleType
def load_plain_state_dict(model, state: dict) -> None
def load_for_inference(project_path, checkpoint_path, device_setting='auto',
                        regenerate_defs=True) -> LoadedModel   # .model .tokenizer
                                                               # .device .model_config
                                                               # .release()
def load_pretrained_for_inference(repo_id, device_setting='auto', progress_callback=None)
    # a ready-made Hub model, no BYLM project and no checkpoint involved
```
The one place a trained model is loaded. `ModelTrainer` calls `exec_defs`,
`resolve_device` and `load_plain_state_dict` too, so the exec-with-the-guard
and the LoRA key remapping each exist exactly once.

**`exec_defs` seeds, it does not set environment variables.** You cannot pass an
argument into a file you exec, but you can seed one: it builds the module with
`module_from_spec`, sets `module.BUILD_DATA` / `module.QUANTIZE`, and only then
runs it. The templates read them with `globals().get('BUILD_DATA', True)`, so
running `defs.py` by hand still gets the documented defaults. There is no
`BYLM_BUILD_DATA` / `BYLM_QUANTIZE` env var any more — those were process-global
and two concurrent loads saw each other's flags. **`QUANTIZE` is set from the
same flag as `BUILD_DATA` on purpose:** a caller not building training data is
not training, and is about to load uncompressed checkpoint weights that will not
go into packed 4-bit layers.

**Load path used by `InferenceVM`** — all of it inside `load_for_inference`:
1. `architecture_builder.generate_model_file` rewrites `defs.py` from
   `config.json` so older projects get the current template.
2. `exec_defs(build_data=False)` (module name `bylm_infer_defs`, separate from
   the trainer's `bylm_defs`) builds the model + tokenizer but not the training
   dataloaders — otherwise loading weights to generate text rebuilds the
   training dataset, which may no longer be cached.
3. The checkpoint loads through the same LoRA-aware `load_plain_state_dict`
   training uses to resume; `LoadedModel.release()` in a `finally` frees VRAM
   on every exit path. Inference no longer instantiates a `ModelTrainer`, so
   it no longer creates `checkpoints/` and `logs/` as a side effect of loading.

---

## The wizard's rule layer — `ui/bridge/`, Qt-free

Three plain-data modules the ViewModel sits on top of. None imports PyQt6, so
all three are tested without a `QGuiApplication`.

### wizard_steps — `ui/bridge/wizard_steps.py`
```python
@dataclass
class Step:
    id, title, qml, done(state) -> bool,
    validate(draft, state) -> str | None,
    apply(vm) | None, preview(vm) | None
SCRATCH_STEPS, FINETUNE_STEPS, INITIAL_STEPS
def bind_handlers(handlers: dict)   # {step_id: (apply, preview)}
def by_id / steps_for / step_ids / title_for / qml_for / is_done
```
One row per step carries everything that step knows. `apply`/`preview` are
`NewProjectVM` methods, so this module can't import them — they are bound in by
`bind_handlers()` **at the bottom of `new_project_vm.py`**, which raises if any
step id is missing a handler. That is deliberate: a step added without a handler
fails at import instead of silently doing nothing when Next is pressed. Both
`getattr(self, f"_next_{sid}")` string lookups are gone.

`"name"` and `"branch"` are complete based on VM state, not disk, so their `done`
is a never-consulted stub; `"configure"` is the placeholder dot shown before a
branch is picked and is never navigable.

### wizard_rules — `ui/bridge/wizard_rules.py`
```python
def blank_state(**overrides) -> dict
class lazy_state(dict)            # expensive entries computed only if a rule asks
def regex_error(pattern) -> str
def effective_hyperparams(draft) -> dict
# one per step, each (draft, state) -> blocking message or None:
validate_name, validate_branch, validate_configure, validate_dataset,
validate_preprocess, validate_tokenizer, validate_architecture,
validate_model, validate_hyperparameters
```
**`NewProjectVM._is_valid` is gone.** Gating is one function per step returning
*the reason the user can't advance*:

    canAdvance  ==  validate(...) is None
    next()      ==  msg = validate(...); show it and stop, or run the apply

The old pair (a bool if-chain for the button plus a differently-worded copy in
each `_next_<id>` handler) had already drifted — the Hub branch of the Dataset
step never re-checked the column choice, so Next ran on zero selected columns.
The message text here is the handler's, verbatim: it is what the user reads.

`state` is the project's workflow-state dict plus four facts a rule needs but a
draft can't know: `vocab_size`, `own_models`, `model_catalog`,
`pretrained_models`. The VM builds a `lazy_state` so that only the step that
actually asks pays for the lookup — `canAdvance` is re-evaluated on every
keystroke and `own_models` globs every project folder. Rules read those keys with
`state[...]`, not `.get()`.

### ProjectDraft — `ui/bridge/project_draft.py`
```python
@dataclass
class ProjectDraft:
    # ~26 fields: identity, mode, dataset, preprocess, tokenizer,
    # architecture, fine-tune base, hyperparams, + the off-thread local parse
    @classmethod
    def load(cls, project_path) / from_config(cls, cfg, project_path='')
    def to_config(self) -> dict
    def config(self) / workflow_state(self) / invalidate(self)
    def vocab_size_on_disk(self)
    def parse_result / guessed_columns / column_choice / dataset_block_reason
    def architecture_config(self, vocab) -> dict
```
Everything the wizard has been told so far, in one dataclass instead of ~26
private attributes on the VM. `from_config`/`to_config` are inverses — the read
side replaces `resumeProject`'s 76-line hand-written rehydrator, the write side
is the same field table read backwards, so the two can't drift.

`workflow_state()` **is** cached (`canAdvance` runs per keystroke and each
uncached call globs the project's `datasets/` and `checkpoints/`); `invalidate()`
is the single drop point and every config write through the VM calls it.
`config()` is deliberately **not** cached: backend workers write `config.json`
behind the VM's back, so a cached copy would go stale with nothing to invalidate
it.

`preprocess_chosen` is what tells "chose to clean nothing" apart from "never
asked" — both are `[]`, and without it the Preprocess step re-applied its "clean"
preset over the user's actual choice on resume.

---

## Error handling

- **Critical (stop execution):** CUDA OOM, corrupted model file, dataset
  download failure, invalid architecture config.
- **Warnings (continue with caution):** batch size too large, unusual
  learning rate, dataset small for the model size.
- **Messages say what to do, not what threw** — e.g. "Not enough GPU memory.
  Try: reduce batch size from 32 to 16 / enable 8-bit quantization / use a
  smaller model" instead of the raw `CUDA out of memory` traceback.
- A preview or estimate must never crash a step — caught and surfaced as text.

---

## Workflow gating

**Rule:** action buttons enable sequentially; completing one step unlocks the next.

| Step | Unlocked by | Checked via |
|---|---|---|
| Select Dataset | always, once a project is selected | — |
| Preprocess Data | `dataset_downloaded` | `config['dataset_name']` set |
| Choose Tokenizer | `dataset_preprocessed` | `Project.dataset_is_prepared()`: `project/datasets/` has files **and** `config['preprocessed_from']` still matches `preprocess_fingerprint(config)` |
| Configure Model | `tokenizer_trained` | `project/tokenizer/metadata.json` exists |
| Set Hyperparameters | `architecture_defined` | `config['model_config']` set |
| Start Training | `hyperparameters_set` | `config['hyperparameters']` present |
| Export Model | `has_checkpoint` | `project/checkpoints/*.pth` exists |

`Project(project_path).workflow_state() -> dict` reads `config.json` +
filesystem markers and returns these flags, plus `training_status` and
`epochs_completed`. In the QML UI they feed the per-step
`wizard_rules.validate_<step>(draft, state)` (whose `None` return is what
`canAdvance` means), `NewProjectVM._first_incomplete_step()` (where a resumed
project reopens), and the stage-aware summary line in `ProjectsModel` (via
`run_outcome`). No separate flag for "base model ready" — `architecture_defined`
already covers it, since the base-model step writes `model_config` and the real
gate is structural (`NewProjectVM._async_done` only advances on worker success).

**Preprocessing invalidation.** `prepared_dataset.prepare` stamps
`config['preprocessed_from']` with `project.preprocess_fingerprint(config)` —
the six fields that decide what lands in `datasets/` (`dataset_source`,
`dataset_name`, `dataset_path`, `dataset_columns`, `preprocess_methods`,
`preprocess_regex`). `dataset_is_prepared()` recomputes it and only counts the
rows if it still matches, so swapping the dataset re-gates the wizard at
Preprocess instead of letting the tokenizer train on the previous dataset's
rows. Add a field to the fingerprint only if it changes the saved rows —
anything else re-gates the wizard for nothing. Nothing is deleted on a mismatch:
the stale rows sit there until the next run, and `prepared_dataset.save` clears
its own folder itself. A project preprocessed before v0.22.7 has no stamp and is
trusted as-is.

---

## Fine-tuning: LoRA / QLoRA

`architecture_builder.generate_model_file` picks ONE model block by
`model_config['base_source']`, then appends a shared tail (tokenizer,
optimizer, loss, dataloaders, scheduler) — the tail exists once so the
padding-mask fix and the `BUILD_DATA` guard can't drift between templates. The
tail opens the prepared rows by NAME (`Project.PREPARED_DIRNAME`, copied as a
literal — the generated file is standalone and cannot import `backend/`), and
keeps its own blank-row filter for the same reason: it is the only guard that
runs on rows BYLM may not have written.

| `base_source` | Model block | Notes |
|---|---|---|
| `scratch` (default) | `GPTDecoder()` | unchanged behaviour |
| `checkpoint` | `GPTDecoder()` + load base `.pth` + `get_peft_model` | dims MUST match the checkpoint; wizard copies the base project's `model_config` + `tokenizer/` verbatim |
| `hf` | `AutoModelForCausalLM.from_pretrained(...)` + optional `BitsAndBytesConfig` + `get_peft_model` + `_LogitsOnly` | real GPT-2 weights from a shared cache |

Extra `model_config` keys: `base_model_name`, `base_snapshot_dir` (hf),
`base_checkpoint` (checkpoint), `lora: {enabled, r, alpha, dropout}`.

**The merge contract — load-bearing.** `ModelTrainer._plain_state_dict()`
folds LoRA adapters into the base weights before every save and unfolds them
right after, so every checkpoint has the same shape whether or not LoRA was
used; Inference, Export and `text_generator` need no LoRA awareness.
`model_loader.load_plain_state_dict()` is the inverse for resume (rewrites
`fc1.weight` -> `fc1.base_layer.weight` before loading). A 4-bit base can't use
that recipe — merging leaves packed `uint8` weights — so the `hf` template
exposes its own `plain_state_dict()` that de-quantizes and transposes instead
(bitsandbytes stores GPT-2's `Conv1D` weights transposed), and a quantized
resume restores `adapter_state_dict` rather than the merged weights.
`tests/test_lora.py` is the executable version of this contract; never weaken
its `strict=True` to `strict=False` — a key mismatch then yields a *random*
model that emits gibberish, and the user blames the model.

**Gotchas:**
- `_LogitsOnly` drops `labels` (HuggingFace models return a result object, not
  a tuple, and would shift internally — but `_collate` already shifted); it
  wraps *outside* peft, which inspects module names/`config`.
- GPT-2 uses `Conv1D`, so `target_modules=['c_attn']` + `fan_in_fan_out=True`
  — not our own models' `fc1`/`fc2`.
- `prepare_model_for_kbit_training` only works on a `PreTrainedModel` — `hf`
  path only, never `GPTDecoder`.
- The optimizer is built over trainable parameters only, so a frozen base
  allocates no optimizer state — pricing every parameter as trainable
  overstated a LoRA run by ~7x.

**Precision:** `hyperparameters['precision']` (`auto|fp32|fp16|bf16`, `auto` ->
bf16 on a capable GPU else fp32) drives `torch.autocast` + `GradScaler` in
`train_epoch`/`evaluate`. One code path — a disabled scaler is a pass-through.
Gradients are `unscale_`d before `clip_grad_norm_`, or clipping silently does
nothing under fp16. `backend/capabilities.py` (`probe()`, `lru_cache`d, never
raises, never called on the UI thread) reports what the machine supports plus a
plain-language reason.
