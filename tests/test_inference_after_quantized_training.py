"""A model fine-tuned with the 4-bit memory saver must still load for Inference.

The checkpoint is written as ordinary uncompressed weights, but defs.py used to
re-read `hyperparameters.quantization` on every exec -- so loading one for
Inference rebuilt a 4-bit model and every layer failed with
"size mismatch ... torch.Size([401408, 1])" (half the elements, one column:
a Params4bit buffer). Reported against a fine-tuned Qwen2.5-0.5B.

What's under test is the handshake: `exec_defs` seeds BUILD_DATA / QUANTIZE into
the module's namespace before running it, and the generated file honours them.
Both tests run a REAL generated defs.py; neither needs a GPU.
"""
import json

import pytest

from backend import architecture_builder, model_loader
from backend.project import Project
from tests.conftest import make_defs_project


@pytest.mark.parametrize('build_data', [True, False])
def test_the_seeded_flags_reach_the_generated_file(tmp_path, build_data):
    """exec_defs' options arrive as module globals, not process-wide state."""
    defs = make_defs_project(tmp_path, build_data=build_data,
                             module_name=f'bylm_seed_{build_data}')

    assert defs.BUILD_DATA is build_data
    # Quantization follows build_data: only a training run may honour the
    # project's setting, because everyone else is about to load a checkpoint.
    assert defs.QUANTIZE is build_data
    assert (defs.data_train is not None) is build_data


def test_two_execs_do_not_see_each_others_flags(tmp_path):
    """The whole point of seeding the namespace: these were process-wide
    environment variables, so an inference load running while a training run
    started could hand the trainer BUILD_DATA=0 and train on nothing."""
    make_defs_project(tmp_path, module_name='bylm_pair_setup')
    project = Project(str(tmp_path))

    training = model_loader.exec_defs(project, build_data=True,
                                      module_name='bylm_pair_training')
    inference = model_loader.exec_defs(project, build_data=False,
                                       module_name='bylm_pair_inference')

    assert (training.BUILD_DATA, training.QUANTIZE) == (True, True)
    assert (inference.BUILD_DATA, inference.QUANTIZE) == (False, False)
    assert training.data_train is not None, "the earlier module must be untouched"


def test_running_defs_by_hand_gets_the_documented_defaults(tmp_path):
    """No seeding at all (`py defs.py`) must still build the training data."""
    make_defs_project(tmp_path, module_name='bylm_defaults_setup')
    src = (tmp_path / 'defs.py').read_text(encoding='utf-8')
    namespace = {'__file__': str(tmp_path / 'defs.py')}

    exec(compile(src, str(tmp_path / 'defs.py'), 'exec'), namespace)

    assert namespace['BUILD_DATA'] is True
    assert namespace['QUANTIZE'] is True
    assert namespace['data_train'] is not None


def test_a_quantized_project_loads_unquantized_for_inference(tmp_path):
    """The real block_hf template, against REAL GPT-2 weights.

    The project asks for the 4-bit memory saver; a non-training exec must build
    an ordinary model anyway, or the checkpoint won't go in.

    Skipped unless gpt2 is already in the HuggingFace cache -- this must never
    trigger a download, so CI just skips it.
    """
    pytest.importorskip('peft')
    hub = pytest.importorskip('huggingface_hub')
    from transformers import AutoTokenizer

    try:
        snapshot = hub.snapshot_download('gpt2', local_files_only=True)
    except Exception:
        pytest.skip('gpt2 is not cached locally; refusing to download')

    mc = {'arch_type': 'gpt2', 'vocab_size': 50257, 'n_layers': 12,
          'd_model': 768, 'n_heads': 12, 'context_window': 1024,
          'base_source': 'hf', 'base_model_name': 'gpt2',
          'base_snapshot_dir': snapshot, 'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0}}
    (tmp_path / 'config.json').write_text(json.dumps(
        {'model_config': mc, 'hyperparameters': {'quantization': '4bit'}}))
    AutoTokenizer.from_pretrained(snapshot).save_pretrained(str(tmp_path / 'tokenizer'))
    (tmp_path / 'tokenizer' / 'metadata.json').write_text(json.dumps(
        {'source': 'pretrained', 'model_name': 'gpt2', 'vocab_size': 50257}))
    architecture_builder.generate_model_file(mc, str(tmp_path))

    defs = model_loader.exec_defs(Project(str(tmp_path)), build_data=False,
                                  module_name='bylm_quant_off_test')

    assert defs._quant == 'none', (
        'a 4-bit project must load UNQUANTIZED for inference; '
        f'got {defs._quant!r}')
    packed = [n for n, p in defs.model.named_parameters()
              if type(p).__name__ in ('Params4bit', 'Int8Params')]
    assert not packed, f'these layers came back compressed: {packed[:3]}'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
