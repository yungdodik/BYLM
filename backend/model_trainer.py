"""
Model training orchestration for LLM training and fine-tuning.
Handles training loops, checkpointing, loss computation, and progress tracking.
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Callable

from backend.project import Project

try:
    import torch
    import torch.nn as nn
    from tqdm import tqdm
    from backend.model_loader import exec_defs, resolve_device, load_plain_state_dict
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from backend import estimates


def _is_out_of_memory_error(exc: BaseException) -> bool:
    """True if `exc` is the graphics card (or other backend) running out of memory.

    `torch.cuda.OutOfMemoryError` covers CUDA on current torch, but the same
    condition also arrives as a plain RuntimeError whose message says "out of
    memory" (older torch, or non-CUDA backends), so both checks are needed.
    """
    if TORCH_AVAILABLE and isinstance(exc, getattr(torch.cuda, 'OutOfMemoryError', ())):
        return True
    return 'out of memory' in str(exc).lower()


class ModelTrainer:
    """Orchestrates model training with checkpointing and progress tracking."""

    def __init__(self, project_path: str, config: Dict):
        """
        Initialize trainer.

        Args:
            project_path: Root path of project
            config: Training configuration (model, dataset, hyperparams, etc.)
        """
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for ModelTrainer. "
                "Install it with: pip install torch transformers"
            )

        self.project_path = Path(project_path)
        self.config = config
        self._project = Project(self.project_path)

        self.checkpoints_dir = self._project.checkpoints_dir
        self.logs_dir = self._project.logs_dir

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Extract components from config
        self.model = config.get('model')
        self.tokenizer = config.get('tokenizer')
        self.optimizer = config.get('optimizer')
        self.loss_fn = config.get('loss_fn', nn.CrossEntropyLoss())
        self.scheduler = config.get('scheduler')
        self.train_dataloader = config.get('train_dataloader')
        self.val_dataloader = config.get('val_dataloader')

        # Training state — device respects the app setting if present
        self.device = resolve_device(config.get('device', 'auto'))
        self.training_state = {
            'current_epoch': 0,
            'global_step': 0,
            'best_loss': float('inf'),
            'losses': [],
            'val_losses': []
        }
        self.is_setup = False
        # Set from config.json hyperparameters in _load_from_defs.
        self._early_stopping = False

        # Mixed precision. Resolved in setup_training(), once the hyperparameters
        # have actually been read off disk. fp32 (i.e. no autocast) until then.
        self._amp_dtype = None
        self.scaler = None
        self._precision_note = ''

    def _load_from_defs(self):
        """Import defs.py from the project directory and populate training objects."""
        module = exec_defs(self._project, build_data=True, module_name='bylm_defs')

        self.model          = getattr(module, 'model',      None)
        self.optimizer      = getattr(module, 'optimizer',  None)
        self.loss_fn        = getattr(module, 'loss_fn',    self.loss_fn)
        # defs.py now builds an LR scheduler (or leaves it None). Without picking
        # it up here the scheduler + warmup settings would still do nothing.
        self.scheduler      = getattr(module, 'scheduler',  self.scheduler)
        self.train_dataloader = getattr(module, 'data_train', None)
        self.val_dataloader   = getattr(module, 'data_val',   None)

        if self.model is None:
            raise ValueError("defs.py did not define a 'model' variable.")
        if self.optimizer is None:
            raise ValueError("defs.py did not define an 'optimizer' variable.")
        if self.train_dataloader is None:
            raise ValueError("defs.py did not define a 'data_train' variable.")

        # The training LOOP reads these from self.config, but merged_config only
        # carries model_config + a few settings — the hyperparameters live in
        # config.json. Inject them so gradient accumulation, gradient clipping
        # and epoch count actually take effect (they silently defaulted before).
        project_cfg = self._project.read_config()
        hp = project_cfg.get('hyperparameters', {})
        for _k in ('num_epochs', 'gradient_accumulation_steps', 'max_grad_norm',
                   'precision'):
            if _k in hp and _k not in self.config:
                self.config[_k] = hp[_k]
        self._early_stopping = bool(hp.get('early_stopping', False))

    def _resolve_precision(self):
        """Turn the 'precision' hyperparameter into an autocast dtype + a scaler.

        'auto' picks bfloat16 on a GPU that supports it and full precision
        everywhere else. Mixed precision on the CPU is slow and patchy, so any
        request for it on the CPU is quietly downgraded to fp32 rather than
        failing the run.

        Returns a plain-language note about anything that was downgraded, or ''.
        """
        requested = str(self.config.get('precision', 'auto') or 'auto').lower()
        on_gpu = self.device.type == 'cuda'
        note = ''

        if requested not in ('auto', 'fp32', 'fp16', 'bf16'):
            note = (f"Unknown precision setting '{requested}' — training will use "
                    "full precision instead.")
            requested = 'fp32'

        if requested == 'auto':
            requested = 'bf16' if (on_gpu and torch.cuda.is_bf16_supported()) else 'fp32'
        elif not on_gpu and requested in ('fp16', 'bf16'):
            note = ("16-bit training needs a graphics card, so this run will use "
                    "full precision on your processor instead.")
            requested = 'fp32'
        elif requested == 'bf16' and not torch.cuda.is_bf16_supported():
            note = ("Your graphics card doesn't support bfloat16, so this run "
                    "will use fp16 instead — it saves the same memory.")
            requested = 'fp16'

        self._amp_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(requested)
        # ponytail: ONE code path for all three precisions. A disabled GradScaler
        # is a pass-through, so fp32 and bf16 run the identical scale/step/update
        # calls as fp16 without branching. Only fp16 actually needs the scaling.
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=(requested == 'fp16' and on_gpu)
        )
        return note

    def _autocast(self):
        """Context manager for the forward pass. A no-op under full precision."""
        return torch.autocast(device_type=self.device.type,
                              dtype=self._amp_dtype or torch.float32,
                              enabled=self._amp_dtype is not None)

    def setup_training(self) -> bool:
        """
        Prepare model, optimizer, and data for training.

        Returns:
            True if setup successful, False otherwise
        """
        try:
            if self.model is None:
                self._load_from_defs()

            if self.model is None:
                raise ValueError("Model not provided in config")
            if self.train_dataloader is None:
                raise ValueError("Training dataloader not provided in config")

            # Move model to device. A 4-bit/8-bit quantized model is already on
            # its device and refuses .to() on some transformers versions.
            if not getattr(self.model, 'is_quantized', False):
                self.model = self.model.to(self.device)

            self._precision_note = self._resolve_precision()

            # Initialize or move optimizer
            if self.optimizer is None:
                raise ValueError("Optimizer not provided in config")

            # Log setup (exclude non-serializable PyTorch objects)
            setup_info = {
                'timestamp': datetime.now().isoformat(),
                'device': str(self.device),
                'model_params': sum(p.numel() for p in self.model.parameters()),
                'trainable_params': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'precision': str(self._amp_dtype).replace('torch.', '') if self._amp_dtype else 'fp32',
            }

            with open(self.logs_dir / 'setup.json', 'w') as f:
                json.dump(setup_info, f, indent=2)

            self.is_setup = True
            return True

        except Exception as e:
            print(f"Training setup failed: {e}")
            return False

    def train(self, resume_from_checkpoint: Optional[str] = None,
              progress_callback: Optional[Callable] = None,
              stop_event=None) -> Dict:
        """
        Execute training loop.

        Args:
            resume_from_checkpoint: Path to checkpoint to resume from
            progress_callback: Function to call with progress updates
            stop_event: Threading event to signal graceful stop

        Returns:
            Training results dictionary
        """
        if not self.is_setup:
            if not self.setup_training():
                return {'success': False, 'error': 'Training setup failed'}

        # Load checkpoint if resuming
        if resume_from_checkpoint:
            try:
                checkpoint = self.load_checkpoint(resume_from_checkpoint)
                self.training_state['current_epoch'] = checkpoint['epoch'] + 1
                self.training_state['global_step'] = checkpoint['global_step']
                self.training_state['losses'] = checkpoint.get('losses', [])
                self.training_state['val_losses'] = checkpoint.get('val_losses', [])
                print(f"Resumed from checkpoint at epoch {checkpoint['epoch']}")
            except Exception as e:
                print(f"Failed to load checkpoint: {e}")
                return {'success': False, 'error': f'Checkpoint load failed: {e}'}

        try:
            num_epochs = self.config.get('num_epochs', 1)

            for epoch in range(self.training_state['current_epoch'], num_epochs):
                self.training_state['current_epoch'] = epoch

                # Check stop signal
                if stop_event and stop_event.is_set():
                    print("Training stopped by user")
                    break

                # Train epoch
                epoch_loss = self.train_epoch(epoch, progress_callback, stop_event)
                self.training_state['losses'].append(epoch_loss)

                # A mid-epoch stop leaves the loop with the event already set.
                # Then this epoch is a half-done fragment: don't spend time
                # validating it (the user asked to end now), and force a save so
                # the work up to the stop still lands on disk.
                interrupted = bool(stop_event and stop_event.is_set())

                # Validate (skipped on an interrupted epoch)
                if self.val_dataloader and not interrupted:
                    val_loss = self.evaluate(self.val_dataloader)
                    self.training_state['val_losses'].append(val_loss)
                else:
                    val_loss = epoch_loss

                # Save checkpoint according to interval setting
                is_best = val_loss < self.training_state['best_loss']
                if is_best:
                    self.training_state['best_loss'] = val_loss

                ckpt_interval = max(1, self.config.get('checkpoint_interval', 1))
                is_last_epoch = (epoch == num_epochs - 1)
                if (epoch + 1) % ckpt_interval == 0 or is_last_epoch or interrupted:
                    self.save_checkpoint(
                        epoch=epoch,
                        step=self.training_state['global_step'],
                        loss=val_loss,
                        is_best=is_best
                    )

                if progress_callback:
                    progress_callback({
                        # 'epoch_end' marks THIS as the once-per-epoch summary.
                        # Mid-epoch batch updates carry 'total_epochs' too, so
                        # anything keying "an epoch just finished" off that flag
                        # fires on the first batch instead (that is what made
                        # Pause stop immediately).
                        'epoch_end': True,
                        'epoch': epoch,
                        'total_epochs': num_epochs,
                        'step': self.training_state['global_step'],
                        'total_steps': self.training_state['global_step'],
                        'loss': epoch_loss,
                        'avg_loss': epoch_loss,
                        'val_loss': val_loss,
                        'global_step': self.training_state['global_step'],
                    })

                # Early stopping — only when the user enabled it. Stops once the
                # validation loss hasn't improved for `patience` epochs. Was
                # never consulted before, so the checkbox did nothing.
                if self._early_stopping and self.should_stop_training(
                        stop_event, val_loss):
                    if progress_callback:
                        progress_callback({
                            'message': 'Early stopping: no improvement.',
                        })
                    break

            return {
                'success': True,
                'final_loss': self.training_state['losses'][-1] if self.training_state['losses'] else None,
                'best_loss': self.training_state['best_loss'],
                'total_steps': self.training_state['global_step'],
                'total_epochs': self.training_state['current_epoch']
            }

        except Exception as e:
            print(f"Training failed: {e}")
            message = self._oom_message() if _is_out_of_memory_error(e) else str(e)
            return {'success': False, 'error': message}

    def release(self):
        """Drop the model/optimizer off the GPU and hand the memory back.

        Nothing did this before, so a finished, stopped or paused run kept the
        whole model resident in VRAM until the app was closed. Safe to call
        more than once, and must never raise — it runs in cleanup paths.
        """
        try:
            if self.model is not None:
                self.model.to('cpu')
        except Exception:
            pass
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_dataloader = None
        self.val_dataloader = None
        self.is_setup = False
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _current_batch_size(self) -> int:
        """Batch size actually in effect, for user-facing messages.

        `_load_from_defs` only copies num_epochs/gradient_accumulation_steps/
        max_grad_norm/precision from config.json into self.config — batch_size
        isn't one of them (it goes straight into the generated DataLoader), so
        read it from config.json directly. self.config is checked first for
        callers (tests) that pass it straight into the config dict.
        """
        if 'batch_size' in self.config:
            return int(self.config['batch_size'])
        try:
            hp = self._project.read_config().get('hyperparameters', {})
            return int(hp.get('batch_size', estimates.DEFAULT_BATCH_SIZE))
        except Exception:
            # This runs while handling a crash — an unreadable config here must
            # not replace the real error with a second one.
            return estimates.DEFAULT_BATCH_SIZE

    def _oom_message(self) -> str:
        """Plain-language explanation + fix for a graphics-card memory error."""
        current = self._current_batch_size()
        suggestion = max(1, current // 2)
        return (
            "Your graphics card ran out of memory during training. To fix this, "
            "either tick \"Use less graphics memory (slower training)\" in the "
            "wizard's advanced hyperparameters, or lower the batch size from "
            f"{current} to {suggestion}."
        )

    def _gpu_memory_label(self) -> str:
        """"6.6 / 8.0 GB" on CUDA, "CPU" otherwise. Never raises — a metric
        must not be able to kill a training run.

        Reads the figure nvidia-smi / Task Manager show. `torch.cuda.mem_get_info`
        under Windows WDDM undercounts (it missed ~1.5 GB of driver-reserved
        memory in testing — 5.1 GB reported vs 6.6 GB in Task Manager), so
        nvidia-smi is the source of truth; mem_get_info is only the fallback when
        nvidia-smi isn't on PATH. The nvidia-smi call is throttled — it runs on
        the per-batch hot path and spawning a process every batch would stall it.
        """
        try:
            if not torch.cuda.is_available() or self.device.type != 'cuda':
                return 'CPU'
            idx = (self.device.index if self.device.index is not None
                   else torch.cuda.current_device())
            now = time.time()
            if (getattr(self, '_gpu_label_cache', None) is not None
                    and now - getattr(self, '_gpu_label_time', 0.0) < 1.5):
                return self._gpu_label_cache
            label = self._query_nvidia_smi(idx)
            if label is None:
                try:
                    free, total_b = torch.cuda.mem_get_info(self.device)
                except TypeError:           # older torch: current device only
                    free, total_b = torch.cuda.mem_get_info()
                used = (total_b - free) / (1024 ** 3)
                total = total_b / (1024 ** 3)
                label = f'{used:.1f} / {total:.1f} GB'
            self._gpu_label_cache = label
            self._gpu_label_time = now
            return label
        except Exception:
            return 'n/a'

    @staticmethod
    def _query_nvidia_smi(idx: int):
        """Used/total VRAM (GB) for GPU `idx` via nvidia-smi — the device-wide
        figure Task Manager reports. Returns None if nvidia-smi is unavailable."""
        try:
            import subprocess
            out = subprocess.run(
                ['nvidia-smi', f'--id={idx}',
                 '--query-gpu=memory.used,memory.total',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            if out.returncode != 0 or not out.stdout.strip():
                return None
            used_mib, total_mib = (float(x) for x in out.stdout.strip().split(','))
            return f'{used_mib / 1024:.1f} / {total_mib / 1024:.1f} GB'
        except Exception:
            return None

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Seconds -> "H:MM:SS" (a duration, e.g. remaining time)."""
        try:
            s = max(int(seconds), 0)
            return f'{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}'
        except Exception:
            return ''

    def train_epoch(self, epoch: int,
                   progress_callback: Optional[Callable] = None,
                   stop_event=None) -> float:
        """
        Execute single training epoch.

        Args:
            epoch: Current epoch number
            progress_callback: Function to call with batch progress
            stop_event: Threading event to signal stop

        Returns:
            Average loss for epoch
        """
        self.model.train()
        if self.scaler is None:  # train_epoch called without setup_training()
            self._resolve_precision()
        total_loss = 0.0
        num_batches = 0
        accum_steps = max(1, self.config.get('gradient_accumulation_steps', 1))
        total_batches = len(self.train_dataloader)
        consecutive_failures = 0
        MAX_CONSECUTIVE_FAILURES = 3

        # A zero-length dataloader means no training happens at all (the loop
        # below never runs). Surface it as a clear error instead of silently
        # "completing" with loss 0 — usually the dataset is smaller than the
        # batch size with drop_last=True, or the preprocessed dataset is empty.
        if total_batches == 0:
            raise ValueError(
                "Training dataloader is empty (0 batches). The preprocessed "
                "dataset is smaller than the batch size, or has no usable rows. "
                "Lower the batch size or use a larger dataset."
            )

        pbar = tqdm(
            enumerate(self.train_dataloader),
            total=total_batches,
            desc=f"Epoch {epoch}"
        )

        self.optimizer.zero_grad()

        epoch_start = time.time()

        for batch_idx, batch in pbar:
            if stop_event and stop_event.is_set():
                break

            try:
                # The loss goes INSIDE autocast too: cross-entropy is on
                # autocast's promote-to-fp32 list, so computing it here is both
                # correct and better-conditioned than doing it outside.
                with self._autocast():
                    if isinstance(batch, dict):
                        batch = {k: v.to(self.device) if hasattr(v, 'to') else v
                                for k, v in batch.items()}
                        outputs = self.model(**batch)
                    else:
                        batch = [b.to(self.device) if hasattr(b, 'to') else b for b in batch]
                        outputs = self.model(*batch)

                    if isinstance(outputs, tuple):
                        logits = outputs[0]
                    else:
                        logits = outputs

                    if isinstance(batch, dict) and 'labels' in batch:
                        labels = batch['labels']
                    elif isinstance(batch, (list, tuple)) and len(batch) > 1:
                        labels = batch[1]
                    else:
                        raise ValueError("Cannot find labels in batch")

                    loss = self.loss_fn(logits.view(-1, logits.size(-1)),
                                       labels.view(-1))

                # Scale loss for gradient accumulation, then backprop
                self.scaler.scale(loss / accum_steps).backward()

                is_update_step = (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == total_batches
                if is_update_step:
                    max_norm = self.config.get('max_grad_norm', 1.0)
                    # Gradients must be un-scaled BEFORE clipping, or the clip
                    # threshold is applied to fp16-scaled values and effectively
                    # does nothing. No-op when the scaler is disabled.
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad()

                logged_loss = loss.item()
                total_loss += logged_loss
                num_batches += 1
                self.training_state['global_step'] += 1
                consecutive_failures = 0

                avg_loss = total_loss / num_batches
                pbar.set_postfix({'loss': f'{avg_loss:.4f}'})

                if progress_callback:
                    # Live resource/throughput metrics. Without these the UI's
                    # LR / Speed / GPU / ETA readouts have nothing to show.
                    elapsed = max(time.time() - epoch_start, 1e-6)
                    done = batch_idx + 1
                    speed = done / elapsed
                    remaining = (total_batches - done) / speed if speed > 0 else 0

                    progress_callback({
                        'epoch': epoch,
                        'total_epochs': self.config.get('num_epochs', 1),
                        'step': batch_idx,
                        'total_steps': total_batches,
                        'loss': logged_loss,
                        'avg_loss': avg_loss,
                        'global_step': self.training_state['global_step'],
                        'learning_rate': self.optimizer.param_groups[0]['lr'],
                        'speed': speed,
                        'gpu_memory': self._gpu_memory_label(),
                        'eta': self._format_duration(remaining),
                    })

            except Exception as e:
                import traceback
                consecutive_failures += 1
                print(f"Error in batch {batch_idx}: {e}\n{traceback.format_exc()}")
                if progress_callback:
                    progress_callback({
                        'status': 'batch_error',
                        'message': self._oom_message() if _is_out_of_memory_error(e) else str(e),
                        'batch': batch_idx,
                    })
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(
                        f"Training aborted: {MAX_CONSECUTIVE_FAILURES} consecutive batch failures. "
                        f"Last error: {e}"
                    ) from e
                continue

        epoch_avg_loss = total_loss / max(num_batches, 1)
        return epoch_avg_loss

    def evaluate(self, eval_dataloader=None) -> float:
        """
        Evaluate model on validation set.

        Args:
            eval_dataloader: Validation dataloader (uses stored one if None)

        Returns:
            Average validation loss
        """
        dataloader = eval_dataloader or self.val_dataloader
        if dataloader is None:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Evaluating", leave=False)
            for batch in pbar:
                try:
                    # Same precision as training, or the two curves on the loss
                    # graph would differ for no reason other than dtype.
                    with self._autocast():
                        if isinstance(batch, dict):
                            batch = {k: v.to(self.device) if hasattr(v, 'to') else v
                                    for k, v in batch.items()}
                            outputs = self.model(**batch)
                        else:
                            batch = [b.to(self.device) if hasattr(b, 'to') else b for b in batch]
                            outputs = self.model(*batch)

                        if isinstance(outputs, tuple):
                            logits = outputs[0]
                        else:
                            logits = outputs

                        if isinstance(batch, dict) and 'labels' in batch:
                            labels = batch['labels']
                        elif isinstance(batch, (list, tuple)) and len(batch) > 1:
                            labels = batch[1]
                        else:
                            continue

                        loss = self.loss_fn(logits.view(-1, logits.size(-1)),
                                           labels.view(-1))

                    total_loss += loss.item()
                    num_batches += 1
                except Exception as e:
                    print(f"Error in eval batch: {e}")
                    continue

        avg_loss = total_loss / max(num_batches, 1)
        self.model.train()
        return avg_loss

    def _plain_state_dict(self):
        """The model's weights in ORDINARY form, whatever was used to train them.

        A LoRA run trains small adapter layers bolted onto a frozen base, so its
        raw state_dict is full of `lora_A`/`lora_B`/`base_layer` keys that a
        normal model cannot load. Folding the adapters into the base weights here
        means every checkpoint this app writes has the same shape: Inference,
        Export and text_generator never need to know a run used LoRA at all.

        The fold is undone immediately afterwards, so training continues with the
        adapters intact and nothing is lost.
        """
        model = self.model
        # A generated defs.py may know something we don't about how to flatten
        # its own model (a 4-bit base has to be de-quantized first, and only the
        # template knows it is quantized). If it offers a way, take it.
        if hasattr(model, 'plain_state_dict'):
            return model.plain_state_dict()
        if not hasattr(model, 'merge_adapter'):
            return model.state_dict()

        model.merge_adapter()
        try:
            return {k.replace('.base_layer.', '.'): v.detach().clone()
                    for k, v in model.get_base_model().state_dict().items()
                    if '.lora_' not in k}
        finally:
            model.unmerge_adapter()

    def _adapter_state_dict(self):
        """Just the LoRA adapter tensors ({} for a model without adapters).

        Saved alongside the merged weights so a run can be RESUMED. The merged
        weights cannot be loaded back into a training model that uses the
        4-bit/8-bit memory saver: they are ordinary uncompressed numbers and
        that model's frozen layers are packed bytes, so every layer is a shape
        mismatch. The adapters are the only thing a LoRA run actually trains --
        the frozen base is identical to what block_hf/block_checkpoint just
        rebuilt from the snapshot -- so restoring these alone restores the run,
        at full precision and with nothing to re-quantize.
        """
        return {k: v.detach().cpu().clone()
                for k, v in self.model.state_dict().items() if '.lora_' in k}

    def _load_adapter_state_dict(self, adapters: Dict):
        """Restore the adapters saved by _adapter_state_dict onto this model."""
        own = set(self.model.state_dict())
        missing = [k for k in adapters if k not in own]
        if missing:
            raise RuntimeError(
                "This checkpoint's trainable layers don't match this model "
                f"(first mismatch: {missing[0]}). It was probably saved from a "
                "project with different fine-tuning settings."
            )
        self.model.load_state_dict(adapters, strict=False)

    def save_checkpoint(self, epoch: int, step: int, loss: float,
                       is_best: bool = False):
        """
        Save training checkpoint.

        Args:
            epoch: Current epoch
            step: Global training step
            loss: Current loss
            is_best: Whether this is best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': step,
            'model_state_dict': self._plain_state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'losses': self.training_state['losses'],
            'val_losses': self.training_state['val_losses'],
            'config': self.config,
            'timestamp': datetime.now().isoformat()
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Resume needs these; Inference and Export ignore them entirely.
        adapters = self._adapter_state_dict()
        if adapters:
            checkpoint['adapter_state_dict'] = adapters

        # Save numbered checkpoint
        checkpoint_path = self.checkpoints_dir / f'{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoints_dir / 'best.pth'
            torch.save(checkpoint, best_path)

        # Prune old checkpoints
        max_ckpts = max(1, self.config.get('max_checkpoints', 5))
        self._prune_old_checkpoints(max_ckpts)

        print(f"Checkpoint saved: {checkpoint_path}")

    def _prune_old_checkpoints(self, max_keep: int):
        """Delete the oldest numbered checkpoints keeping only max_keep on disk."""
        numbered = self._project.numbered_checkpoints()
        for old in numbered[:-max_keep]:
            try:
                old.unlink()
            except Exception:
                pass

    def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """
        Load training checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Checkpoint dictionary with metadata
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # Restore model state. Adapters first when they are there: a LoRA run's
        # frozen base is already correct straight out of the template, so the
        # merged weights are the wrong thing to push back in -- and impossible
        # to, under the 4-bit/8-bit memory saver. See _adapter_state_dict.
        if checkpoint.get('adapter_state_dict'):
            self._load_adapter_state_dict(checkpoint['adapter_state_dict'])
        elif 'model_state_dict' in checkpoint:
            try:
                load_plain_state_dict(self.model, checkpoint['model_state_dict'])
            except Exception as exc:
                if any('.lora_' in k for k in self.model.state_dict()):
                    # Written before adapters were saved. Fine to generate from,
                    # but its adapters are gone, so continuing the run would
                    # silently discard the fine-tuning already done.
                    raise RuntimeError(
                        "This checkpoint was saved by an older version of the "
                        "app and can't be trained further — it can still be "
                        "used to write text and exported. To train for longer, "
                        "start a new run."
                    ) from exc
                raise

        # Restore optimizer state
        if 'optimizer_state_dict' in checkpoint and self.optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Restore scheduler state
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint

    def should_stop_training(self, stop_event, current_loss: float,
                           patience: int = 3) -> bool:
        """
        Check if training should stop (user signal or convergence).

        Args:
            stop_event: Threading event
            current_loss: Current loss value
            patience: Epochs without improvement before stopping

        Returns:
            True if training should stop
        """
        if stop_event and stop_event.is_set():
            return True

        # Early stopping check
        if len(self.training_state['val_losses']) > patience:
            recent_losses = self.training_state['val_losses'][-patience:]
            if all(loss > self.training_state['best_loss'] for loss in recent_losses):
                print(f"No improvement for {patience} epochs, stopping")
                return True

        return False



