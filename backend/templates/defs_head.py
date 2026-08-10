"""
Auto-generated project definitions -- GPT-2 style causal language model.
Provides: model, tokenizer, optimizer, loss_fn, data_train, data_val
"""

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import DataLoader

_PROJECT_DIR = Path(__file__).parent

with open(_PROJECT_DIR / 'config.json') as _f:
    _cfg = json.load(_f)

_mc = _cfg.get('model_config', {})
_hp = _cfg.get('hyperparameters', {})

# Two switches the app can hand this file before running it: it seeds them into
# this module's namespace (backend/model_loader.exec_defs), so `globals().get`
# picks them up. Run this file yourself and you simply get the defaults below.
#   BUILD_DATA  build the training dataloaders at the bottom of this file. The
#               app turns it off when it only wants the model and tokenizer
#               (Inference, Export) -- rebuilding the dataset there is pointless
#               and fails outright if its cache was cleared.
#   QUANTIZE    honour the project's 4-bit/8-bit memory saver. The app turns it
#               off for anything that is about to load a checkpoint: checkpoints
#               are always saved as ordinary uncompressed weights, so a
#               quantized model would be a shape mismatch on every layer.
BUILD_DATA = globals().get('BUILD_DATA', True)
QUANTIZE = globals().get('QUANTIZE', True)

# Architecture hyper-params (read from config.json at import time)
VOCAB_SIZE = int(_mc.get('vocab_size', 30000))
N_LAYERS   = int(_mc.get('n_layers',   6))
D_MODEL    = int(_mc.get('d_model',    512))
N_HEADS    = int(_mc.get('n_heads',    8))
CTX_LEN    = int(_mc.get('context_window', 512))
D_FF       = D_MODEL * 4
DROPOUT    = 0.1
# Gradient checkpointing: trade ~30% slower training for much less GPU memory,
# by not keeping every layer's intermediates around and recomputing them
# during the backward pass instead. Same math, same learning -- just less to
# hold in memory at once.
GRAD_CKPT  = bool(_hp.get('gradient_checkpointing', False))


class _CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert D_MODEL % N_HEADS == 0, "d_model must be divisible by n_heads"
        self.n_heads    = N_HEADS
        self.head_dim   = D_MODEL // N_HEADS
        self.c_attn     = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.c_proj     = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.attn_drop  = nn.Dropout(DROPOUT)
        self.resid_drop = nn.Dropout(DROPOUT)
        self.register_buffer(
            'bias',
            torch.tril(torch.ones(CTX_LEN, CTX_LEN)).view(1, 1, CTX_LEN, CTX_LEN),
        )

    def forward(self, x, past=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(D_MODEL, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # KV cache: bolt this step's key/value onto the ones already computed
        # for earlier tokens, so we never redo work for tokens already seen.
        if past is not None:
            past_k, past_v = past
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        past_len = k.shape[-2] - T
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        # Trap: with a cache there's 1 new query but past_len+T keys, so the
        # mask can't be the top-left square anymore -- it has to be shifted
        # down/right to line up query position `past_len..past_len+T` against
        # every key up to and including itself.
        att = att.masked_fill(
            self.bias[:, :, past_len:past_len + T, :past_len + T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y)), (k, v)


class _FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(D_MODEL, D_FF,    bias=False)
        self.fc2  = nn.Linear(D_FF,    D_MODEL, bias=False)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x), approximate='tanh')))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(D_MODEL)
        self.attn = _CausalSelfAttention()
        self.ln2  = nn.LayerNorm(D_MODEL)
        self.ffn  = _FFN()

    def forward(self, x, past=None):
        attn_out, present = self.attn(self.ln1(x), past=past)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present


class GPTDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_emb = nn.Embedding(CTX_LEN, D_MODEL)
        self.drop    = nn.Dropout(DROPOUT)
        # ModuleList (not Sequential) so forward() can loop and pass a
        # per-layer cache through -- Sequential only ever calls each module
        # with one argument. Both name children "0", "1", ... the same way,
        # so this does not change any saved-checkpoint key.
        self.blocks  = nn.ModuleList([_Block() for _ in range(N_LAYERS)])
        self.ln_f    = nn.LayerNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)
        # GPT-2 scales the layers that write back into the residual stream, so
        # its variance does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith('c_proj.weight') or name.endswith('fc2.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * N_LAYERS))

    @staticmethod
    def _init_weights(module):
        # Every weight starts at N(0, 0.02), the same as GPT-2. PyTorch's default
        # for nn.Embedding is N(0, 1); tied to lm_head that makes the very first
        # logits ~27x too large, so a fresh model starts at a loss of ~320 instead
        # of ln(vocab_size) and spends early training digging out of the hole.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, 'bias', None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, labels=None, past=None, use_cache=False):
        B, T = input_ids.shape
        # Trap: with a cache the new token isn't position 0, it's wherever the
        # previous tokens left off -- get this wrong and every cached step
        # thinks it's still the very first token in the sequence.
        past_len = 0 if past is None else past[0][0].shape[-2]
        pos = torch.arange(past_len, past_len + T, device=input_ids.device)
        x   = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        presents = [] if use_cache else None
        # Only checkpoint while actually training -- during eval() there's no
        # backward pass to save memory for, so recomputing would be pure waste.
        # Also never checkpoint while use_cache is on: generation reuses the
        # cache precisely to skip recomputing past tokens, which is the
        # opposite of what checkpointing does.
        do_ckpt = GRAD_CKPT and self.training and not use_cache
        for i, block in enumerate(self.blocks):
            layer_past = past[i] if past is not None else None
            if do_ckpt:
                # use_reentrant=False replays the exact RNG state during
                # recomputation, so dropout drops the same positions both
                # times -- and unlike the old reentrant mode, it doesn't need
                # a grad-carrying input, which matters for the frozen-base
                # LoRA path where the embeddings never require grad.
                x, present = torch.utils.checkpoint.checkpoint(
                    block, x, layer_past, use_reentrant=False)
            else:
                x, present = block(x, past=layer_past)
            if use_cache:
                presents.append(present)
        x   = self.ln_f(x)
        logits = self.lm_head(x)   # [B, T, VOCAB_SIZE]
        if use_cache:
            return logits, presents
        return logits
