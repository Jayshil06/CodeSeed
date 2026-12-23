"""Find the model files. They are published on Hugging Face and downloaded once."""

import os
from importlib.resources import files
from pathlib import Path

MODEL = "jayshil06/CodeSeed-1"
# An exact commit, so a new model upload never changes an installed CLI.
REVISION = "83d94c63481889f4544e3f2815187b242eeda11d"
NAMES = (
    "transformer.pt",
    "bpe.json",
    "weights.bin",
    "config.json",
    "language.bin",
    "language.json",
    "references.jsonl",
)


def local(name):
    """Return a locally trained or bundled file, or None."""
    path = files("codeseed") / name
    return path if path.is_file() else None


def hub():
    """Load the download library without its progress bars and cache warnings."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import huggingface_hub
    from huggingface_hub.utils import disable_progress_bars, logging

    disable_progress_bars()
    logging.set_verbosity_error()
    return huggingface_hub


def ready():
    if all(map(local, NAMES)):
        return True
    cached = hub().try_to_load_from_cache
    return all(
        local(name) or isinstance(cached(MODEL, name, revision=REVISION), str) for name in NAMES
    )


def asset(name):
    if path := local(name):
        return path
    fetch = hub().hf_hub_download
    try:
        # Files cached for an exact commit are returned without using the network.
        return Path(fetch(MODEL, name, revision=REVISION, token=False))
    except Exception as exc:
        raise ValueError(
            "I couldn't download the model files. Check your internet connection and try again."
        ) from exc


def download():
    for name in NAMES:
        asset(name)
