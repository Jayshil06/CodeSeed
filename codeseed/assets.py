"""Find the model files. They are published on Hugging Face and downloaded once."""

import os
from importlib.resources import files
from pathlib import Path

# Exact commits, so a new model upload never changes an installed CLI.
REVISION = "3ccbe76288f668df4e31a998bca5e047c2dca21c"
REVISION_1_2 = "b80bae7ed79ec00a7e1cd69a1982c977418c34bb"
REVISION_1_3 = "9f671d9a1eaf62f1129d4a5f17638d908cd3ec57"
# Models the CLI offers, by the name /model and --model take: display name, repository, commit.
MODELS = {
    "codeseed-1.1": ("CodeSeed 1.1", "jayshil06/CodeSeed-1", REVISION),
    "codeseed-1.2": ("CodeSeed 1.2", "jayshil06/CodeSeed-1", REVISION_1_2),
    "codeseed-1.3": ("CodeSeed 1.3", "jayshil06/CodeSeed-1.3", REVISION_1_3),
}
DEFAULT = "codeseed-1.3"
# Models trained with references in the prompt. CodeSeed 1.1 was not, so it answers without them.
# CodeSeed 1.2 was. CodeSeed 1.3, the default, chats instead and gets its examples through chat.py.
REFERENCE_MODELS = {"codeseed-1.2"}
# The download size of each model's files, for the question before the download.
SIZES = {"codeseed-1.1": "245 MB", "codeseed-1.2": "380 MB", "codeseed-1.3": "1.3 GB"}
# One line on each model for the /model picker.
ABOUT = {
    "codeseed-1.1": "Answers on its own",
    "codeseed-1.2": "Uses examples from its pack and the docs",
    "codeseed-1.3": "Chats, explains and reads your files",
}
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
EXTRA = {"codeseed-1.2": ("references.db",)}
# Models in the standard Hugging Face layout, which chat and call tools (codeseed/chat.py). They need
# only these files, and they share CodeSeed 1.2's reference pack.
CHAT_FILES = ("config.json", "model.safetensors", "tokenizer.json")
CHAT_MODELS = {"codeseed-1.3"}
# Chat models trained to write files and run commands (chat.EDIT_TOOLS). Others only read.
EDIT_MODELS = set()
SHARED = {"references.db": ("jayshil06/CodeSeed-1", REVISION_1_2)}


def names(key=None):
    """A model's files, by default the selected model's."""
    key = key or selected
    return CHAT_FILES + ("references.db",) if key in CHAT_MODELS else NAMES + EXTRA.get(key, ())


def source(name, key=None):
    """The (repository, commit) a model's file comes from."""
    key = key or selected
    return SHARED[name] if key in CHAT_MODELS and name in SHARED else MODELS[key][1:]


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


def ready(key=None):
    """Whether a model's files, by default the selected model's, are here without a download."""
    key = key or selected
    if all(map(local, names(key))):
        return True

    def cached(name):
        repo, revision = source(name, key)
        return isinstance(hub().try_to_load_from_cache(repo, name, revision=revision), str)

    return all(local(name) or cached(name) for name in names(key))


def asset(name):
    if path := local(name):
        return path
    fetch = hub().hf_hub_download
    repo, revision = source(name)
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
    """Select a model by its name, display name or version, such as "codeseed-1.1", "CodeSeed 1.1" or "1.1"."""
    wanted = "-".join(key.lower().split())
    key = next((k for k, v in MODELS.items() if wanted in (k, k.removeprefix("codeseed-"), "-".join(v[0].lower().split()))), None)
    if key is None:
        raise ValueError("I don't have that model. Available: " + ", ".join(MODELS) + ".")
    global selected
    selected = key
    return key
