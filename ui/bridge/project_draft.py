"""ProjectDraft — everything the New Project wizard has been told so far.

One plain dataclass instead of ~26 private attributes scattered over
NewProjectVM, so a new wizard input is one field here rather than "add a
`self._x`, add a property, add a writer, remember a line in resumeProject".

No Qt import (imported by non-Qt tests, same rule as wizard_steps.py), and no
signals: the VM's pyqtProperty setters are views onto this and emit for it.

`load()` and `to_config()` are inverses — the read side is what resumeProject
used to hand-roll, the write side is the same field table read backwards, so
the two cannot drift.

`workflow_state()` is cached, because canAdvance is re-asked on every keystroke
and each uncached call globs the project's datasets/ and checkpoints/ dirs.
Anything that writes config.json through the VM calls `invalidate()`.
config() is deliberately NOT cached: backend workers (dataset_manager's
preprocess_and_save) write config.json behind the VM's back, so a cached copy
would go stale with nothing to invalidate it.
"""

from dataclasses import dataclass, field
from pathlib import Path

from backend import dataset_choice
from backend.project import Project


@dataclass
class ProjectDraft:
    # identity
    project_path: str = ""
    project_name: str = ""
    name_input: str = ""
    # build mode: committed (`mode`) vs. the radio button's pending value
    mode: str = ""
    mode_input: str = ""
    # dataset. `dataset_source` is "hub" (default) or "local" — never inferred
    # from dataset_input looking like a path (spec §3.1). `dataset_columns` is
    # the OVERRIDE: None means "use the guess".
    dataset_source: str = "hub"
    dataset_input: str = ""
    dataset_columns: dict = None
    # preprocess. `preprocess_chosen` tells "chose to clean nothing" apart from
    # "never asked" — both are an empty list.
    preprocess_methods: list = field(default_factory=list)
    preprocess_regex: str = ""
    preprocess_chosen: bool = False
    # tokenizer ("pretrained" is the friendly default; "custom" trains one)
    tokenizer_mode: str = "pretrained"
    base_tokenizer: str = ""
    tokenizer_type: str = "bpe"
    vocab_size: int = 30000
    # architecture (scratch branch)
    arch_layers: int = 12
    arch_dmodel: int = 768
    arch_heads: int = 12
    arch_context: int = 1024
    # fine-tune branch: base weights + this branch's own context window
    # (0 = untouched, use what the Base model step wrote)
    base_source: str = "hf"
    base_model: str = ""
    base_checkpoint: str = ""
    hp_context: int = 0
    hyperparams: dict = field(default_factory=dict)

    # ---- not config-backed: the off-thread local-dataset selection parse ----
    # None until a parse has succeeded for the CURRENT dataset_input;
    # {'path':.., 'result': LocalLoadResult} once it has.
    local_parse: dict = None
    local_parse_error: str = ""

    _state_cache: dict = field(default=None, repr=False, compare=False)

    # ======================================================================
    # config.json <-> draft
    # ======================================================================
    @classmethod
    def load(cls, project_path):
        """Rehydrate a half-configured project off disk."""
        draft = cls(project_path=project_path or "")
        return cls.from_config(draft.config(), project_path)

    @classmethod
    def from_config(cls, cfg, project_path=""):
        """Rehydrate from an already-read config dict. The inverse of
        to_config() — round-tripped in tests/test_wizard_rules.py."""
        draft = cls(project_path=project_path or "")
        draft.project_name = cfg.get("project_name") or (
            Path(project_path).name if project_path else "")

        mode = cfg.get("build_mode", "")
        draft.mode = mode if mode in ("scratch", "finetune") else ""
        draft.mode_input = draft.mode

        # A missing dataset_source reads as "hub" (spec §3.1) — no migration
        # needed for projects saved before local datasets existed.
        draft.dataset_source = cfg.get("dataset_source", "hub")
        if draft.dataset_source == "local":
            draft.dataset_input = cfg.get("dataset_path", "")
        elif cfg.get("dataset_name"):
            draft.dataset_input = cfg["dataset_name"]
        if cfg.get("dataset_columns"):
            draft.dataset_columns = dict(cfg["dataset_columns"])

        draft.preprocess_regex = cfg.get("preprocess_regex", "")
        # "preprocess_methods" is only in config once that step has run, so its
        # PRESENCE means a deliberate choice -- including a deliberate [].
        # Without this the Preprocess step sees an empty list and silently
        # re-applies the "clean" preset over what the user actually picked.
        if "preprocess_methods" in cfg:
            draft.preprocess_methods = list(cfg["preprocess_methods"] or [])
            draft.preprocess_chosen = True

        tok = cfg.get("tokenizer") or {}
        if tok.get("source") == "pretrained":
            draft.tokenizer_mode = "pretrained"
            draft.base_tokenizer = tok.get("model_name", "")
        elif tok.get("source") == "custom" or tok.get("type"):
            draft.tokenizer_mode = "custom"
        if tok.get("type"):
            draft.tokenizer_type = tok["type"]
        if tok.get("vocab_size"):
            try:
                draft.vocab_size = int(tok["vocab_size"])
            except (TypeError, ValueError):
                pass

        mc = cfg.get("model_config") or {}
        if mc:
            draft.arch_layers = int(mc.get("n_layers", draft.arch_layers))
            draft.arch_dmodel = int(mc.get("d_model", draft.arch_dmodel))
            draft.arch_heads = int(mc.get("n_heads", draft.arch_heads))
            draft.arch_context = int(mc.get("context_window", draft.arch_context))
            draft.hp_context = int(mc.get("context_window", 0) or 0)
            if mc.get("base_source") == "hf":
                draft.base_source = "hf"
                draft.base_model = mc.get("base_model_name", "")
            elif mc.get("base_source") == "checkpoint":
                draft.base_source = "checkpoint"
                # base_checkpoint is the resolved .pth file
                # (<project>/checkpoints/<n>.pth); the picker wants the PROJECT
                # path, same as the "model" step's own picker uses.
                ckpt = mc.get("base_checkpoint", "")
                if ckpt:
                    draft.base_checkpoint = str(Path(ckpt).parent.parent)
        if cfg.get("hyperparameters"):
            draft.hyperparams = dict(cfg["hyperparameters"])
        return draft

    def to_config(self) -> dict:
        """The config.json keys this draft owns, such that
        `ProjectDraft.load()` of the result reproduces those same fields.

        The per-step Next handlers write DERIVED values too (tokenizer info read
        back off disk, a resolved snapshot dir, dataset_stats), which is why
        they still write their own dicts — this is the field-for-field half.
        """
        cfg = {"project_name": self.project_name, "build_mode": self.mode,
               "dataset_source": self.dataset_source,
               "preprocess_regex": self.preprocess_regex}
        if self.dataset_source == "local":
            cfg["dataset_path"] = self.dataset_input
            cfg["dataset_name"] = Path(self.dataset_input).name \
                if self.dataset_input else ""
        else:
            cfg["dataset_path"] = ""
            cfg["dataset_name"] = self.dataset_input
        if self.dataset_columns:
            cfg["dataset_columns"] = dict(self.dataset_columns)
        if self.preprocess_chosen:
            cfg["preprocess_methods"] = list(self.preprocess_methods)
        tok = {"vocab_size": self.vocab_size}
        if self.tokenizer_mode == "pretrained":
            tok.update(source="pretrained", model_name=self.base_tokenizer)
        else:
            tok.update(source="custom", type=self.tokenizer_type)
        cfg["tokenizer"] = tok
        mc = {"n_layers": self.arch_layers, "d_model": self.arch_dmodel,
              "n_heads": self.arch_heads,
              "context_window": self.hp_context or self.arch_context}
        if self.mode == "finetune":
            mc["base_source"] = self.base_source
            if self.base_source == "checkpoint":
                # load() reads the PROJECT path back out of the .pth path.
                mc["base_checkpoint"] = str(
                    Path(self.base_checkpoint) / "checkpoints" / "0.pth") \
                    if self.base_checkpoint else ""
            else:
                mc["base_model_name"] = self.base_model
        cfg["model_config"] = mc
        if self.hyperparams:
            cfg["hyperparameters"] = dict(self.hyperparams)
        return cfg

    # ======================================================================
    # Disk reads
    # ======================================================================
    def config(self) -> dict:
        return Project(self.project_path).read_config() if self.project_path else {}

    def workflow_state(self) -> dict:
        """Cached — see the module docstring. `invalidate()` drops it."""
        if self._state_cache is None:
            try:
                self._state_cache = Project(self.project_path).workflow_state() \
                    if self.project_path else {}
            except Exception:
                self._state_cache = {}
        return self._state_cache

    def invalidate(self):
        """The ONE cache-invalidation point: every config write goes through it."""
        self._state_cache = None

    def vocab_size_on_disk(self):
        """The tokenizer's vocabulary size — the only place vocab_size may come
        from (CLAUDE.md: it belongs to the tokenizer, never the architecture UI)."""
        return Project(self.project_path).vocab_size() if self.project_path else None

    # ======================================================================
    # Derived values the wizard rules and the VM both need
    # ======================================================================
    def parse_result(self):
        """The current local parse's LocalLoadResult, or None."""
        return self.local_parse["result"] if self.local_parse else None

    def guessed_columns(self) -> dict:
        return dataset_choice.guess_from_parse(self.parse_result())

    def column_choice(self):
        """The override if there is one, else the live guess."""
        return self.dataset_columns or self.guessed_columns()

    def dataset_block_reason(self):
        """None if the CURRENT local selection is good to advance from; else
        dataset_choice.NOT_READY or the exact blocking notice text."""
        ready = bool(self.local_parse
                     and self.local_parse.get("path") == self.dataset_input
                     and not self.local_parse_error)
        return dataset_choice.block_reason(
            self.parse_result(), self.column_choice(), ready)

    def architecture_config(self, vocab) -> dict:
        """The model_config the Architecture step validates and saves."""
        return {"type": "custom", "arch_type": "gpt2", "vocab_size": vocab,
                "n_layers": self.arch_layers, "d_model": self.arch_dmodel,
                "n_heads": self.arch_heads, "context_window": self.arch_context}
