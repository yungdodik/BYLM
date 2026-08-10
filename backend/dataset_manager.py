"""The Hub half of getting a dataset: the curated catalog, the download, the
global cache. An ingredient of backend/prepared_dataset.py, which is the front
door — a project's rows, and whether they are still valid, are answered there.

The few methods below that reach back through that door are compatibility
wrappers (`_door()`); new code should call `prepared_dataset` directly.
"""
import os
import shutil

from datasets import load_dataset, load_from_disk

from backend import hf_mode
from config import DATASETS_CACHE_DIR
# The module, not just the name: `dataset_manager.dataset_preprocessor` is how
# tests and older callers reach the preprocessing menu through this one.
from backend import dataset_preprocessor
from backend.dataset_preprocessor import ensure_text_column


def _door():
    """backend.prepared_dataset, imported on use rather than at module level:
    it holds the front door and this module is one of the ingredients behind
    it, so a top-level import here would be a cycle."""
    from backend import prepared_dataset
    return prepared_dataset


def local_choice(result, choice: dict = None):
    """Moved to prepared_dataset.local_choice — kept as a name so
    tools/make_test_datasets.py and older callers still resolve."""
    return _door().local_choice(result, choice)


class DatasetManager:
    # Datasets whose HF repo is a loading script (unsupported by datasets>=4).
    # These are fetched as raw text from a stable URL and wrapped locally.
    DIRECT_TEXT_DATASETS = {
        'karpathy/tiny_shakespeare':
            'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
    }

    def __init__(self):
        """Initialize DatasetManager with global cache directory"""
        self.global_cache = str(DATASETS_CACHE_DIR)
        os.makedirs(self.global_cache, exist_ok=True)

    # ------------------------------------------------------------------
    # Cache / offline helpers
    # ------------------------------------------------------------------

    def _direct_local_dir(self, huggingface_id: str) -> str:
        """Local Arrow-dataset directory for a direct-text dataset."""
        safe = huggingface_id.replace('/', '__')
        return os.path.join(self.global_cache, '_direct', safe)

    def _download_direct_text(self, huggingface_id: str, progress_callback=None,
                              force_redownload: bool = False):
        """Fetch a raw-text dataset from a URL and wrap it as a DatasetDict."""
        from datasets import Dataset, DatasetDict

        local_dir = self._direct_local_dir(huggingface_id)
        if force_redownload and os.path.isdir(local_dir):
            if progress_callback:
                progress_callback("Deleting cached copy for re-download...")
            shutil.rmtree(local_dir, ignore_errors=True)
        if os.path.isdir(local_dir):
            if progress_callback:
                progress_callback("Loading cached dataset...")
            return load_from_disk(local_dir)

        import urllib.request
        url = self.DIRECT_TEXT_DATASETS[huggingface_id]
        if progress_callback:
            progress_callback(f"Downloading text from {url} ...")
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw = resp.read().decode('utf-8')

        lines = [ln for ln in raw.split('\n') if ln.strip()]
        if progress_callback:
            progress_callback(f"Building dataset ({len(lines):,} rows)...")

        dataset = DatasetDict({'train': Dataset.from_dict({'text': lines})})
        os.makedirs(os.path.dirname(local_dir), exist_ok=True)
        dataset.save_to_disk(local_dir)
        if progress_callback:
            progress_callback("Saved to cache.")
        return dataset

    def get_available_datasets(self) -> dict:
        """
        Get list of available public datasets
        """

        # NOTE: datasets>=4.0 dropped support for loading-script datasets.
        # Only Parquet/standard-format datasets load now, so the catalog is
        # limited to entries verified to work on the installed stack.
        # tiny_shakespeare is handled via a direct text download (see
        # DIRECT_TEXT_DATASETS) because its HF repo is a loading script.
        data_dict = {
            # Small datasets (for testing/experimentation)
            'wikitext-2': {
                'name': 'WikiText-2',
                'size': '12 MB',
                'samples': '36,718',
                'description': 'Small Wikipedia dataset for quick experimentation and testing',
                'recommended_vocab_size': 30000,
                'streaming': False,
                'best_for': 'Testing pipelines, small models',
                'huggingface_id': 'wikitext',
                'config': 'wikitext-2-raw-v1'
            },

            'tiny_shakespeare': {
                'name': 'Tiny Shakespeare',
                'size': '1 MB',
                'samples': '40,000',
                'description': 'Complete works of Shakespeare, great for character-level models',
                'recommended_vocab_size': 5000,
                'streaming': False,
                'best_for': 'Quick testing, learning, character-level models',
                'huggingface_id': 'karpathy/tiny_shakespeare',
                'config': None
            },

            # Medium datasets (for serious training)
            'wikitext-103': {
                'name': 'WikiText-103',
                'size': '500 MB',
                'samples': '1,801,350',
                'description': 'Large Wikipedia dataset with longer context, good for medium models',
                'recommended_vocab_size': 50000,
                'streaming': False,
                'best_for': 'Training small to medium language models',
                'huggingface_id': 'wikitext',
                'config': 'wikitext-103-raw-v1'
            },

            # Instruction/Chat datasets (for fine-tuning)
            'alpaca': {
                'name': 'Alpaca',
                'size': '20 MB',
                'samples': '52,002',
                'description': 'Instruction-following dataset generated by GPT-3.5',
                'recommended_vocab_size': 32000,
                'streaming': False,
                'best_for': 'Instruction fine-tuning, chat models',
                'huggingface_id': 'tatsu-lab/alpaca',
                'config': None
            },

            'dolly': {
                'name': 'Databricks Dolly',
                'size': '15 MB',
                'samples': '15,011',
                'description': 'High-quality human-generated instruction-response pairs',
                'recommended_vocab_size': 32000,
                'streaming': False,
                'best_for': 'Instruction tuning, high-quality responses',
                'huggingface_id': 'databricks/databricks-dolly-15k',
                'config': None
            },

            'oasst1': {
                'name': 'OpenAssistant Conversations',
                'size': '100 MB',
                'samples': '161,443',
                'description': 'Multi-turn conversations with human feedback',
                'recommended_vocab_size': 32000,
                'streaming': False,
                'best_for': 'Conversational AI, RLHF training',
                'huggingface_id': 'OpenAssistant/oasst1',
                'config': None
            },

            # NOTE: HuggingFaceH4/ultrachat_200k was measured and left out on
            # purpose — its conversation lives in `messages`, a list of
            # role/content dicts that ensure_text_column can't read, so the
            # only string columns left to train on are the prompt and a hex id.

            'alpaca_cleaned': {
                'name': 'Alpaca (Cleaned)',
                'size': '38 MB',
                'samples': '51,760',
                'description': 'The Alpaca instruction set with known errors and hallucinated answers fixed',
                'recommended_vocab_size': 32000,
                'streaming': False,
                'best_for': 'Instruction fine-tuning',
                'huggingface_id': 'yahma/alpaca-cleaned',
                'config': None
            },

            'tiny_stories': {
                'name': 'TinyStories',
                'size': '1.9 GB',
                'samples': '2,141,709',
                'description': 'Short, simple children\'s stories written for training small models, good for a first taste of coherent generation',
                'recommended_vocab_size': 10000,
                'streaming': False,
                'best_for': 'Small models, quick experiments',
                'huggingface_id': 'roneneldan/TinyStories',
                'config': None
            },
        }

        return data_dict

    def get_dataset_info(self, dataset_name: str) -> dict:
        """Catalog entry for a dataset key from get_available_datasets(), or {}."""
        return self.get_available_datasets().get(dataset_name, {})

    def _resolve_id(self, dataset_name: str, config: str = None) -> tuple:
        """(huggingface_id, config) for a catalog key OR a browsed dataset.

        Two naming schemes meet here. The curated catalog uses its own short
        keys ('wikitext-2') and carries the real id + config in its entry. The
        online browser hands back the id the user picked, and a dataset whose
        collection has several versions arrives as 'id:config' — WikiText, C4
        and GSM8K are all like that, so without the split their repo id would
        read 'wikitext:wikitext-2-raw-v1' and nothing would load.
        """
        from backend.dataset_search import split_dataset_id

        info = self.get_dataset_info(dataset_name)
        if info:
            return info.get('huggingface_id', dataset_name), config or info.get('config')
        huggingface_id, picked = split_dataset_id(dataset_name)
        return huggingface_id, config or picked

    def resolve(self, dataset_name: str, source_path=None, choice: dict = None):
        """Catalog key -> (huggingface_id, config) -> load_dataset_from_cache.
        The one place that lookup-then-load chain lives.

        A local `source_path` is not this module's business: it is handed to
        `prepared_dataset.rows`, which is the ONE place the two sources are
        told apart. Nothing below the hand-off runs for it, so a local path
        provably cannot reach `split_dataset_id` or `load_dataset` (spec §3.2).
        """
        if source_path:
            door = _door()
            return door.rows(door.Source(dataset_name, source_path, choice, True))
        huggingface_id, config = self._resolve_id(dataset_name)
        return self.load_dataset_from_cache(huggingface_id, config, choice=choice)

    def check_dataset_downloaded(self, dataset_name: str) -> bool:
        """Whether a dataset (catalog key or browsed id) is already cached."""
        return self.check_dataset_exists(*self._resolve_id(dataset_name))

    def download_dataset(self, dataset_name: str, config: str = None, project_path: str = None,
                         progress_callback=None, force_redownload: bool = False,
                         source_path=None, choice: dict = None):
        """
        Download a dataset to the global HuggingFace cache.

        Args:
            dataset_name: A catalog key (e.g. 'wikitext-2'); falls back to
                treating it as a raw HuggingFace id (or DIRECT_TEXT_DATASETS
                key) if it isn't in the catalog
            config: Dataset configuration/subset (defaults to the catalog's)
            project_path: Unused; kept for signature compatibility
            progress_callback: Function called with status strings. Byte counts
                are NOT reported here — the UI's download strip reads those
                straight off tqdm (see ui/bridge/download_bus.py).
            force_redownload: If True, ignore the existing cache and fetch fresh
                bytes from the network (used by the "Re-download" button)
            source_path: A local file/folder path. When set there is nothing
                to download — resolve() hands it to the one router (spec §3.2)
                and nothing below this point (huggingface_id lookup,
                load_dataset) is ever reached.
            choice: Column choice to pass through ensure_text_column, or None
                to guess.

        Returns:
            The loaded dataset object (Dataset or DatasetDict)
        """
        if source_path:
            return self.resolve(dataset_name, source_path, choice)

        huggingface_id, config = self._resolve_id(dataset_name, config)

        action = "Re-downloading" if force_redownload else "Downloading"
        print(f"{action} {huggingface_id} to global cache...")

        # Loading-script datasets (e.g. tiny_shakespeare) are fetched directly.
        if huggingface_id in self.DIRECT_TEXT_DATASETS:
            return self._download_direct_text(
                huggingface_id, progress_callback, force_redownload
            )

        # force_redownload re-fetches bytes even when a complete cache exists.
        # Without this, load_dataset() just returns the cached copy and nothing
        # is actually downloaded.
        download_mode = 'force_redownload' if force_redownload else None

        try:
            # online(): a cache probe on another thread must not flip HF into
            # offline mode underneath this download (see backend/hf_mode.py).
            with hf_mode.online():
                if config:
                    dataset = load_dataset(huggingface_id, config, cache_dir=self.global_cache,
                                           download_mode=download_mode)
                else:
                    dataset = load_dataset(huggingface_id, cache_dir=self.global_cache,
                                           download_mode=download_mode)

            print(f"Downloaded {huggingface_id}")
            # Fail here, while the user is still on the dataset step, rather
            # than three steps later with an empty training set.
            return ensure_text_column(dataset, choice)

        except Exception as e:
            print(f"Error downloading {huggingface_id}: {e}")
            raise

    def check_dataset_exists(self, huggingface_id: str, config: str = None) -> bool:
        """Check if a dataset is cached WITHOUT ever triggering a download."""
        # Direct-text datasets live in a local Arrow directory.
        if huggingface_id in self.DIRECT_TEXT_DATASETS:
            return os.path.isdir(self._direct_local_dir(huggingface_id))

        # Probe the HF cache in offline mode: a missing dataset raises instead
        # of downloading (the old reuse_cache_if_exists path would download).
        try:
            with hf_mode.offline():
                if config:
                    load_dataset(huggingface_id, config, cache_dir=self.global_cache)
                else:
                    load_dataset(huggingface_id, cache_dir=self.global_cache)
            return True
        except Exception:
            return False

    def load_dataset_from_cache(self, huggingface_id: str, config: str = None,
                                choice: dict = None):
        """
        Load dataset from global cache (without re-downloading)

        Returns:
            Dataset object
        """
        if huggingface_id in self.DIRECT_TEXT_DATASETS:
            local_dir = self._direct_local_dir(huggingface_id)
            if not os.path.isdir(local_dir):
                raise FileNotFoundError(
                    f"Dataset {huggingface_id} not in cache. Download it first."
                )
            return load_from_disk(local_dir)

        if not self.check_dataset_exists(huggingface_id, config):
            raise FileNotFoundError(
                f"Dataset {huggingface_id} not in cache. Download it first."
            )

        # Load in offline mode so this read can never re-download.
        with hf_mode.offline():
            if config:
                dataset = load_dataset(huggingface_id, config, cache_dir=self.global_cache)
            else:
                dataset = load_dataset(huggingface_id, cache_dir=self.global_cache)

        # The single place a dataset enters the app: whatever the source names
        # its text column, everything downstream sees 'text'.
        return ensure_text_column(dataset, choice)

    # ------------------------------------------------------------------
    # Compatibility wrappers onto backend/prepared_dataset.py
    #
    # Preparing a project's dataset is one idea with one owner now; these three
    # stay because the wizard and the tests still ask this object for it.
    # `manager=self` so a caller that monkeypatched or configured THIS instance
    # keeps being the one that loads.
    # ------------------------------------------------------------------

    def preprocess_and_save(self, dataset_name: str, methods: list,
                            project_path: str, progress_callback=None,
                            regex: str = '', source_path=None, choice: dict = None):
        """Preprocess a dataset — Hub catalog key, or a local file/folder when
        `source_path` is set — and save it into the project. (ok, message)."""
        door = _door()
        return door.prepare(
            project_path,
            door.Source(dataset_name, source_path or '', choice, bool(source_path)),
            methods, regex=regex, progress=progress_callback, manager=self)

    def preview_dataset(self, dataset_name: str = '', num_samples: int = 5,
                        source_path=None, choice: dict = None) -> list:
        """Sample rows of the FINAL training text (spec §4.8)."""
        door = _door()
        return door.preview(
            door.Source(dataset_name, source_path or '', choice, bool(source_path)),
            num_samples, manager=self)

    def _preview_samples(self, dataset, num_samples: int = 5) -> list:
        return _door().samples(dataset, num_samples)


    # ponytail: get_dataset_stats lived here — 80 lines, no caller, and it
    # returned 'total_samples' while every reader wanted 'num_samples', so
    # wiring it up would still have measured nothing. The one number the UI
    # reads is now counted where the dataset is downloaded (NewProjectVM.
    # _next_dataset), from the same split training uses.

    # ponytail: validate_dataset_for_training lived here — 85 lines, no caller
    # anywhere in the app and no test. Its 'minimum required is 1000 samples'
    # rule would have refused a small personal dataset the moment anyone wired
    # it up, and its emptiness checks now duplicate ensure_text_column and the
    # blank-row filter in defs_tail.py. Removed rather than left as a trap.

