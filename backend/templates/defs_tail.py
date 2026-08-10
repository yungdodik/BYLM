
# Tokenizer
_tok_dir  = _PROJECT_DIR / 'tokenizer'
_tok_meta = json.loads((_tok_dir / 'metadata.json').read_text())

if _tok_meta.get('source') == 'pretrained':
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(_tok_dir))
    # GPT-2 (and some other decoders) ship without a pad token, so padding a
    # batch would crash. Reuse the end-of-text token for padding — the standard
    # fix. _collate masks the padded positions out of the loss via the
    # attention mask, so this does not teach the model to emit end-of-text.
    # A few older tokenizers (openai-gpt, ctrl, moshi) have no end-of-text token
    # EITHER, so fall through to whatever they do have. Never add a NEW token —
    # that grows the vocabulary past the base model's embedding table. Which id
    # ends up used barely matters, since _collate masks those positions out.
    if tokenizer.pad_token is None:
        for _cand in (tokenizer.eos_token, tokenizer.unk_token, tokenizer.bos_token):
            if _cand is not None:
                tokenizer.pad_token = _cand
                break
        else:
            tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0)
else:
    from tokenizers import Tokenizer as _RawTok
    from transformers import PreTrainedTokenizerFast
    _raw = _RawTok.from_file(str(_tok_dir / 'tokenizer.json'))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=_raw,
        unk_token='[UNK]', pad_token='[PAD]',
        bos_token='[BOS]',  eos_token='[EOS]',
    )

# Instruction-format constants. _RESPONSE_MARKER is a DELIBERATE duplicate of
# dataset_preprocessor.RESPONSE_MARKER — this generated defs.py must stay
# standalone and never import backend/, so the string is copied here instead.
_RESPONSE_MARKER = '### Response:'
_EOS = tokenizer.eos_token or ''
# The prompt mask in _collate assumes an example's real tokens start at
# position 0. Some pretrained repos ship padding_side='left', which puts them
# at the END — the mask would then cover padding and leave the prompt scored,
# which is the exact bug it exists to prevent. Right padding is the norm for
# training a decoder anyway, so pin it rather than handle both.
tokenizer.padding_side = 'right'

# Reproducibility — was hard-coded before, so the "Random seed" setting did nothing.
_seed = int(_hp.get('seed', 42))
torch.manual_seed(_seed)

# Optimizer — honor the chosen type (this was hard-coded to AdamW, so the
# optimizer dropdown had no effect on training).
_lr = float(_hp.get('learning_rate', 3e-4))
_wd = float(_hp.get('weight_decay', 0.01))
_opt = str(_hp.get('optimizer', 'adamw')).lower()
# Only the parameters that actually learn. Identical to model.parameters() for a
# from-scratch run; under LoRA it is just the adapters, so the optimizer never
# allocates state for the frozen base.
_trainable = [_p for _p in model.parameters() if _p.requires_grad]
if _opt == 'adam':
    optimizer = torch.optim.Adam(_trainable, lr=_lr, weight_decay=_wd)
elif _opt == 'sgd':
    optimizer = torch.optim.SGD(_trainable, lr=_lr, momentum=0.9,
                                weight_decay=_wd)
elif _opt == 'adagrad':
    optimizer = torch.optim.Adagrad(_trainable, lr=_lr, weight_decay=_wd)
else:
    optimizer = torch.optim.AdamW(_trainable, lr=_lr, weight_decay=_wd)

# Loss
loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

# DataLoaders + LR scheduler.
#
# Inference only needs `model` and `tokenizer`, and building the training data
# there is both pointless and risky (the dataset cache may have been cleared,
# which would make an import that only wants the weights fail outright). So the
# whole data half is skipped when BUILD_DATA is False (see the top of this
# file); training leaves it at its default True and gets the dataloaders.
data_train = None
data_val = None
scheduler = None

if BUILD_DATA:
    _batch = int(_hp.get('batch_size', 4))

    def _collate(examples):
        texts = [ex['text'] for ex in examples if ex.get('text')]
        if not texts:
            # This used to return a batch of zeros, which trains the model on
            # token id 0 and produces a believable loss curve for a model that
            # learned nothing. Blank rows are filtered out when the dataset is
            # loaded, so reaching this means the data is not what we think it
            # is -- say so instead of inventing numbers.
            raise RuntimeError(
                "A batch of training examples had no text in it. The dataset "
                "may be damaged — re-run the dataset step to rebuild it."
            )

        # Instruction-formatted rows (dataset_preprocessor.format_instruct):
        # remember the prompt-only prefix, for masking below, and append EOS
        # so the model learns to STOP after the answer instead of running to
        # the token limit. Appending goes inside the real text, so it lands
        # inside the attention mask (unmasked positions teach nothing) —
        # text_generator.py already stops on eos_token_id, so nothing else
        # needs to change there. A row without the marker is untouched.
        prompts = [t[:t.index(_RESPONSE_MARKER) + len(_RESPONSE_MARKER)]
                   if _RESPONSE_MARKER in t else None for t in texts]
        texts = [t + _EOS if p is not None else t
                 for t, p in zip(texts, prompts)]

        enc = tokenizer(
            texts,
            truncation=True,
            max_length=CTX_LEN + 1,
            padding='max_length',
            return_tensors='pt',
        )
        ids = enc['input_ids']               # [B, CTX_LEN+1]
        # Padding must NOT be scored. Every example is padded out to the full
        # window, so a short sentence is a handful of real tokens followed by
        # hundreds of [PAD]. Left unmasked, ~95% of the training signal is
        # "predict padding" — the model dutifully learns exactly that, reaches a
        # deceptively low loss, and at inference emits filler that decodes to an
        # empty string. attention_mask is 0 at padded positions; -100 is the
        # ignore_index the loss function is already built with.
        real = enc['attention_mask'][:, 1:]  # [B, CTX_LEN]  non-pad positions
        labels = ids[:, 1:].clone()          # [B, CTX_LEN]  (next-token targets)
        labels[real == 0] = -100

        # Instruction rows: also mask the PROMPT half, so loss only scores the
        # answer — without this the model spends most of its budget learning
        # to predict the question back. One batched tokenizer call gets each
        # prompt's true length; labels[j] predicts ids[j+1], so masking
        # [:n-1] scores exactly tokens >= n (the answer onward).
        _idx = [i for i, p in enumerate(prompts) if p is not None]
        if _idx:
            _plens = tokenizer([prompts[i] for i in _idx], truncation=True,
                               max_length=CTX_LEN + 1)['input_ids']
            for i, _pids in zip(_idx, _plens):
                n = len(_pids)
                # max(0, ...): n == 0 would mask the WHOLE row via [:-1].
                # min(..., real[i].sum() - 1): the NaN GUARD. If the prompt
                # alone overruns the context window, every label would go to
                # -100, and model_trainer.py's loss uses reduction='mean' with
                # no finite check, so one such batch writes NaN into every
                # weight and the loss curve dies silently. This clamp keeps at
                # least one scored position per row.
                cut = max(0, min(n - 1, int(real[i].sum()) - 1))
                labels[i, :cut] = -100

        return {'input_ids': ids[:, :-1],    # [B, CTX_LEN]
                'labels':    labels}

    import datasets as _hfd
    # The prepared rows by NAME (backend/project.py's PREPARED_DIRNAME, copied
    # here because this generated file must never import backend/). Taking
    # whatever iterdir() handed back first was the only reason saving had to
    # wipe the whole datasets/ folder to guarantee a single entry. The fallback
    # is for a project prepared before the name was fixed, and for
    # tools/compat_scan.py, which writes its own folder.
    _ds_dir  = _PROJECT_DIR / 'datasets'
    _ds_path = _ds_dir / 'preprocessed_data'
    if not _ds_path.exists():
        _ds_path = next(_ds_dir.iterdir())
    _ds      = _hfd.load_from_disk(str(_ds_path))
    if hasattr(_ds, 'keys'):
        _split = 'train' if 'train' in _ds else next(iter(_ds.keys()))
        _ds    = _ds[_split]

    # The last line of defence on blank rows, and NOT redundant with the
    # forced drop_empty_rows filter that built these rows: this file also
    # opens datasets/ folders BYLM did not just write — a project prepared by
    # an older version, or by tools/compat_scan.py. It is the only guard that
    # runs on the rows training actually reads, and it cannot import
    # backend/, so the rule is copied rather than shared. Left to _collate, an
    # all-blank batch has nothing to tokenize, and the alternatives there are
    # to fabricate a batch (which trains the model on padding and looks like a
    # normal loss curve) or to kill a running job over a few empty rows.
    _ds = _ds.filter(lambda _ex: isinstance(_ex.get('text'), str) and _ex['text'].strip())
    if len(_ds) == 0:
        raise ValueError(
            "Every row of this dataset is empty, so there is nothing to train "
            "on. Go back to the dataset step and pick a different dataset."
        )

    # "Validate on a separate dataset" toggle: when off, use ALL data for
    # training and skip the held-out split entirely.
    _use_val = bool(_hp.get('use_validation', True))
    if _use_val:
        _n_val   = max(1, int(len(_ds) * 0.05))
        _ds_dict = _ds.train_test_split(test_size=_n_val, seed=_seed)
        _train_ds, _val_ds = _ds_dict['train'], _ds_dict['test']
    else:
        _train_ds, _val_ds = _ds, None

    # drop_last=False so datasets smaller than one batch still yield a batch
    # (the collate pads every sequence to a fixed length, so a smaller final
    # batch is fine). drop_last=True here would give 0 batches on small data
    # and training would silently do nothing.
    data_train = DataLoader(
        _train_ds, batch_size=_batch, shuffle=True,
        collate_fn=_collate, drop_last=False,
    )
    data_val = DataLoader(
        _val_ds, batch_size=_batch, shuffle=False,
        collate_fn=_collate, drop_last=False,
    ) if _val_ds is not None else None

    # LR scheduler (optional) — built AFTER the dataloaders so it knows how many
    # optimizer steps a run has. Was never created before, so the scheduler and
    # warmup-steps settings had no effect. The trainer calls scheduler.step().
    _sched = str(_hp.get('scheduler', 'constant')).lower()
    _epochs = int(_hp.get('num_epochs', 1))
    _accum  = max(1, int(_hp.get('gradient_accumulation_steps', 1)))
    _warmup = int(_hp.get('warmup_steps', 0))
    _steps_per_epoch = max(1, (len(data_train) + _accum - 1) // _accum)
    _total_steps = max(1, _steps_per_epoch * _epochs)
    if _sched in ('linear', 'cosine'):
        import math as _math
        from torch.optim.lr_scheduler import LambdaLR
        def _lr_lambda(step):
            if _warmup > 0 and step < _warmup:
                return float(step) / float(max(1, _warmup))
            _p = float(step - _warmup) / float(max(1, _total_steps - _warmup))
            _p = min(max(_p, 0.0), 1.0)
            if _sched == 'cosine':
                return max(0.0, 0.5 * (1.0 + _math.cos(_math.pi * _p)))
            return max(0.0, 1.0 - _p)
        scheduler = LambdaLR(optimizer, _lr_lambda)
    elif _sched == 'step':
        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(optimizer, step_size=_steps_per_epoch, gamma=0.5)
    # 'constant' -> no scheduler (LR stays fixed)
