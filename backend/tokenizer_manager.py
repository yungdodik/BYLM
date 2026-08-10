"""
Tokenizer management for BYLM.
Handles training custom tokenizers and loading pre-trained ones from HuggingFace.
"""

import json
import shutil
from pathlib import Path
from typing import Optional, Callable, Iterator

from backend import hf_mode

TOKENIZERS_AVAILABLE = False
TOKENIZERS_IMPORT_ERROR: str = None

try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE, WordPiece, Unigram
    from tokenizers.trainers import BpeTrainer, WordPieceTrainer, UnigramTrainer
    from tokenizers.pre_tokenizers import ByteLevel, Whitespace
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.normalizers import NFD, Lowercase, StripAccents, Sequence as NormSequence
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    TOKENIZERS_AVAILABLE = True
except Exception as e:
    TOKENIZERS_IMPORT_ERROR = f"{type(e).__name__}: {e}"


TOKENIZER_TYPES = {
    'bpe': {
        'name': 'BPE (Byte-Pair Encoding)',
        'description': (
            'Used by GPT-2 and RoBERTa. Merges the most frequent character pairs '
            'repeatedly to build a subword vocabulary. Best general-purpose choice '
            'for text generation tasks.'
        ),
        'recommended_vocab': 30000,
    },
    'wordpiece': {
        'name': 'WordPiece',
        'description': (
            'Used by BERT. Splits words into subwords based on how much they '
            'increase the likelihood of the training data. Works best for '
            'English classification and understanding tasks.'
        ),
        'recommended_vocab': 30000,
    },
    'unigram': {
        'name': 'Unigram',
        'description': (
            'Used by T5, XLNet, and ALBERT. Probabilistic model that starts with '
            'a large vocabulary and prunes it down. Good choice for multilingual '
            'text and when you want a balanced vocabulary.'
        ),
        'recommended_vocab': 32000,
    },
}

PRETRAINED_TOKENIZERS = {
    'gpt2': {
        'name': 'GPT-2',
        'description': 'BPE tokenizer, 50,257 vocab. Use with GPT-2 models.',
        'vocab_size': 50257,
    },
    'bert-base-uncased': {
        'name': 'BERT (uncased)',
        'description': 'WordPiece, 30,522 vocab. Lowercases all text before tokenizing.',
        'vocab_size': 30522,
    },
    'bert-base-cased': {
        'name': 'BERT (cased)',
        'description': 'WordPiece, 28,996 vocab. Preserves capitalization.',
        'vocab_size': 28996,
    },
    't5-small': {
        'name': 'T5',
        'description': 'SentencePiece/Unigram, 32,100 vocab. Use with T5 models.',
        'vocab_size': 32100,
    },
}

DEFAULT_SPECIAL_TOKENS = ['[UNK]', '[PAD]', '[BOS]', '[EOS]']


def _require_tokenizers():
    if not TOKENIZERS_AVAILABLE:
        detail = (
            f"\nUnderlying error: {TOKENIZERS_IMPORT_ERROR}"
            if TOKENIZERS_IMPORT_ERROR else ""
        )
        raise ImportError(
            "The 'tokenizers' and 'transformers' packages could not be loaded. "
            "Install with: pip install transformers tokenizers"
            + detail
        )


def get_available_tokenizer_types() -> dict:
    return TOKENIZER_TYPES


def get_available_pretrained() -> dict:
    return PRETRAINED_TOKENIZERS


# ------------------------------------------------------------------
# Training a custom tokenizer
# ------------------------------------------------------------------

def train_tokenizer(
    tokenizer_type: str,
    project_path: str,
    vocab_size: int,
    special_tokens: Optional[list] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Train a tokenizer on the project's preprocessed Arrow dataset.

    Looks for data in {project_path}/datasets/.
    Raises FileNotFoundError if no preprocessed data exists.

    Returns path to the saved tokenizer directory.
    """
    _require_tokenizers()

    if special_tokens is None:
        special_tokens = list(DEFAULT_SPECIAL_TOKENS)

    if tokenizer_type not in TOKENIZER_TYPES:
        raise ValueError(
            f"Unknown tokenizer type '{tokenizer_type}'. "
            f"Choose from: {list(TOKENIZER_TYPES)}"
        )

    if progress_callback:
        progress_callback(
            f"Initializing {TOKENIZER_TYPES[tokenizer_type]['name']} tokenizer..."
        )

    tokenizer, trainer = _build_tokenizer_and_trainer(
        tokenizer_type, vocab_size, special_tokens
    )

    text_iter = _load_text_iterator(project_path, progress_callback)

    if progress_callback:
        progress_callback(f"Training tokenizer (vocab size target: {vocab_size:,})...")

    tokenizer.train_from_iterator(text_iter, trainer=trainer)

    actual_vocab = tokenizer.get_vocab_size()

    if progress_callback:
        progress_callback(f"Training complete. Actual vocab size: {actual_vocab:,}")
        progress_callback("Saving tokenizer to project...")

    save_dir = _save_custom_tokenizer(
        tokenizer, tokenizer_type, actual_vocab, special_tokens, project_path
    )

    if progress_callback:
        progress_callback("Tokenizer saved.")

    return save_dir


def _build_tokenizer_and_trainer(
    tokenizer_type: str, vocab_size: int, special_tokens: list
):
    if tokenizer_type == 'bpe':
        tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=False,
        )
    elif tokenizer_type == 'wordpiece':
        tokenizer = Tokenizer(WordPiece(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.normalizer = NormSequence([NFD(), Lowercase(), StripAccents()])
        trainer = WordPieceTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            show_progress=False,
        )
    else:  # unigram
        tokenizer = Tokenizer(Unigram())
        tokenizer.pre_tokenizer = Whitespace()
        trainer = UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            unk_token='[UNK]',
            show_progress=False,
        )
    return tokenizer, trainer


def _load_text_iterator(
    project_path: str,
    progress_callback: Optional[Callable] = None,
) -> Iterator[str]:
    """Yield text strings from the project's prepared dataset."""
    from backend import prepared_dataset

    if progress_callback:
        progress_callback(
            f"Loading dataset from '{prepared_dataset.directory(project_path).name}'...")
    return prepared_dataset.texts(project_path)


def _save_custom_tokenizer(
    tokenizer: 'Tokenizer',
    tokenizer_type: str,
    vocab_size: int,
    special_tokens: list,
    project_path: str,
) -> str:
    save_dir = Path(project_path) / 'tokenizer'
    save_dir.mkdir(parents=True, exist_ok=True)

    tokenizer.save(str(save_dir / 'tokenizer.json'))

    metadata = {
        'source': 'custom',
        'type': tokenizer_type,
        'vocab_size': vocab_size,
        'special_tokens': special_tokens,
    }
    with open(save_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    return str(save_dir)


# ------------------------------------------------------------------
# Loading a pre-trained tokenizer
# ------------------------------------------------------------------

def load_pretrained_tokenizer(
    model_name: str,
    project_path: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Download a pre-trained tokenizer from HuggingFace and save it to the project.

    Returns path to the saved tokenizer directory.
    """
    _require_tokenizers()
    from config import TOKENIZERS_CACHE_DIR

    save_dir = Path(project_path) / 'tokenizer'

    # Reuse if this exact tokenizer is already saved in the project — avoids
    # any copying every time the dialog is reopened.
    existing = get_tokenizer_info(project_path)
    if (existing and existing.get('source') == 'pretrained'
            and existing.get('model_name') == model_name):
        if progress_callback:
            progress_callback(f"'{model_name}' already in this project — reusing.")
        return str(save_dir)

    # Shared app-level cache: a pre-trained tokenizer is downloaded from
    # HuggingFace ONCE, stored here, then reused (copied) by every project.
    shared_dir = Path(TOKENIZERS_CACHE_DIR) / model_name.replace('/', '__')
    shared_meta = shared_dir / 'metadata.json'

    if shared_meta.exists():
        if progress_callback:
            progress_callback(f"Reusing '{model_name}' from the shared tokenizer cache...")
        vocab_size = int(json.loads(shared_meta.read_text()).get('vocab_size', 0))
    else:
        if progress_callback:
            progress_callback(
                f"Downloading '{model_name}' from HuggingFace (first time only)..."
            )
        # online(): see backend/hf_mode.py — a dataset cache probe on another
        # thread would otherwise flip HF offline in the middle of this fetch.
        with hf_mode.online():
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        shared_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(shared_dir))
        vocab_size = tokenizer.vocab_size
        shared_meta.write_text(json.dumps({
            'source': 'pretrained',
            'type': 'pretrained',
            'model_name': model_name,
            'vocab_size': vocab_size,
        }, indent=2))
        if progress_callback:
            progress_callback("Cached in shared tokenizer folder for reuse.")

    # Copy from the shared cache into the project so the project stays
    # self-contained (training/architecture keep reading project/tokenizer).
    if progress_callback:
        progress_callback("Copying tokenizer into project...")
    save_dir.mkdir(parents=True, exist_ok=True)
    for item in shared_dir.iterdir():
        if item.name == 'metadata.json':
            continue  # project metadata is written separately below
        dest = save_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)

    metadata = {
        'source': 'pretrained',
        'type': 'pretrained',
        'model_name': model_name,
        'vocab_size': vocab_size,
    }
    with open(save_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    if progress_callback:
        progress_callback(f"Done. Vocab size: {vocab_size:,}")

    return str(save_dir)


# ------------------------------------------------------------------
# Loading from project
# ------------------------------------------------------------------

def load_tokenizer_from_project(project_path: str):
    """
    Load whichever tokenizer is saved in the project.

    Returns a HuggingFace tokenizer object.
    Raises FileNotFoundError if no tokenizer has been set up.
    """
    metadata = get_tokenizer_info(project_path)
    if metadata is None:
        raise FileNotFoundError(
            "No tokenizer found in this project. "
            "Please set up a tokenizer before training."
        )

    tokenizer_dir = Path(project_path) / 'tokenizer'

    if metadata.get('source') == 'pretrained':
        return AutoTokenizer.from_pretrained(str(tokenizer_dir))

    raw = Tokenizer.from_file(str(tokenizer_dir / 'tokenizer.json'))
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token='[UNK]',
        pad_token='[PAD]',
        bos_token='[BOS]',
        eos_token='[EOS]',
    )


# ------------------------------------------------------------------
# Preview and validation
# ------------------------------------------------------------------

def preview_tokenization(project_path: str, text: str) -> dict:
    """
    Tokenize a sample string and return tokens + ids for display.

    Returns dict with keys 'tokens', 'ids', 'count', 'vocab_size', or 'error'.
    """
    try:
        tokenizer = load_tokenizer_from_project(project_path)
        encoding = tokenizer(text)
        ids = encoding['input_ids']
        tokens = tokenizer.convert_ids_to_tokens(ids)
        return {
            'tokens': tokens,
            'ids': ids,
            'count': len(tokens),
            'vocab_size': tokenizer.vocab_size,
        }
    except Exception as e:
        return {'error': str(e)}


def validate_tokenizer(project_path: str, sample_texts: list) -> dict:
    """
    Check unknown-token rate and average tokens-per-sample on a list of texts.

    Returns dict with 'vocab_size', 'avg_tokens_per_sample', 'unk_rate',
    'is_valid', 'warning', or 'error'.
    """
    try:
        tokenizer = load_tokenizer_from_project(project_path)
        unk_id = tokenizer.unk_token_id
        total_tokens = 0
        total_unk = 0

        for text in sample_texts:
            ids = tokenizer.encode(text)
            total_tokens += len(ids)
            if unk_id is not None:
                total_unk += sum(1 for i in ids if i == unk_id)

        unk_rate = total_unk / max(total_tokens, 1)
        warning = None
        if unk_rate >= 0.05:
            warning = (
                f"{unk_rate:.1%} of tokens are [UNK]. "
                "Consider increasing vocab size or choosing a different tokenizer type."
            )

        return {
            'vocab_size': tokenizer.vocab_size,
            'avg_tokens_per_sample': round(total_tokens / max(len(sample_texts), 1), 1),
            'unk_rate': unk_rate,
            'is_valid': unk_rate < 0.05,
            'warning': warning,
        }
    except Exception as e:
        return {'error': str(e), 'is_valid': False}


# ------------------------------------------------------------------
# Info helpers
# ------------------------------------------------------------------

def get_tokenizer_info(project_path: str) -> Optional[dict]:
    """Return metadata.json contents for the project tokenizer, or None if not set."""
    metadata_path = Path(project_path) / 'tokenizer' / 'metadata.json'
    if not metadata_path.exists():
        return None
    with open(metadata_path) as f:
        return json.load(f)


def tokenizer_display_name(project_path: str) -> str:
    """Human-readable summary of the current tokenizer for UI labels."""
    info = get_tokenizer_info(project_path)
    if info is None:
        return 'None'
    if info.get('source') == 'pretrained':
        name = info.get('model_name', 'Unknown')
        vocab = info.get('vocab_size', 0)
        return f"{name} (pretrained, {vocab:,} vocab)"
    type_name = TOKENIZER_TYPES.get(
        info.get('type', ''), {}
    ).get('name', info.get('type', 'Custom'))
    vocab = info.get('vocab_size', 0)
    return f"Custom {type_name} ({vocab:,} vocab)"
