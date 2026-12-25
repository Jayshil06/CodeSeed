"""Find the model files. They are published on Hugging Face and downloaded once."""

import os
from importlib.resources import files
from pathlib import Path

# An exact commit, so a new model upload never changes an installed CLI.
REVISION = "3ccbe76288f668df4e31a998bca5e047c2dca21c"
# Models the CLI offers, by the name /model and --model take: display name, repository, commit.
MODELS = {"codeseed-1.1": ("CodeSeed 1.1", "jayshil06/CodeSeed-1", REVISION)}
DEFAULT = "codeseed-1.1"
# Models trained with references in the prompt. CodeSeed 1.1 was not, so it answers without them.
# CodeSeed 1.2 joins only if its evaluation shows that references help.
REFERENCE_MODELS = set()
selected = DEFAULT
# Why the model files are unavailable, set after a failed or declined download. Later requests then
# use only cached files instead of waiting on the network again, and show this reason.
offline = ""
NAMES = (
    "transformer.pt",
    "bpe.json",
    "weights.bin",
    "config.json",
    "language.bin",
    "language.json",
    "references.jsonl",
)
# Files only some models publish, such as the reference pack of a model trained to use references.
EXTRA = {}


def names():
    """The selected model's files."""
    return NAMES + EXTRA.get(selected, ())


def local(name):
    """Return a locally trained or bundled file, or None."""
    path = files("codeseed") / name
    return path if path.is_file() else None


def label():
    """The selected model's name, marked when files in the package folder replace the published ones."""
    name = MODELS[selected][0]
    return f"{name} (local files)" if any(map(local, names())) else name


def hub():
    """Load the download library without its progress bars and cache warnings."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import huggingface_hub
    from huggingface_hub.utils import disable_progress_bars, logging

    disable_progress_bars()
    logging.set_verbosity_error()
    return huggingface_hub


def ready():
    if all(map(local, names())):
        return True
    cached = hub().try_to_load_from_cache
    _, repo, revision = MODELS[selected]
    return all(
        local(name) or isinstance(cached(repo, name, revision=revision), str) for name in names()
    )


def asset(name):
    if path := local(name):
        return path
    fetch = hub().hf_hub_download
    _, repo, revision = MODELS[selected]
    try:
        # Files cached for an exact commit are returned without using the network.
        return Path(fetch(repo, name, revision=revision, token=False, local_files_only=bool(offline)))
    except Exception as exc:
        raise ValueError(
            offline or "I couldn't download the model files. Check your internet connection and try again."
        ) from exc


def download():
    global offline
    try:
        for name in names():
            asset(name)
    except ValueError as exc:
        offline = str(exc)
        raise


def choose(key):
    """Select a model by its name or display name. Returns its key."""
    key = next((k for k, v in MODELS.items() if key.lower() in (k, v[0].lower())), None)
    if key is None:
        raise ValueError("I don't have that model. Available: " + ", ".join(MODELS) + ".")
    global selected
    selected = key
    return key
