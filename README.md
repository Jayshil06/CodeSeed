# 🍃 CodeSeed

[![Release](https://img.shields.io/github/v/release/Jayshil06/CodeSeed)](https://github.com/Jayshil06/CodeSeed/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)

A small coding assistant for your terminal. It writes and fixes short Python code, and it runs on your own computer. No account, API key or cloud service needed.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.10 or newer (3.13 recommended) and [Git](https://git-scm.com/downloads).

**1. Download CodeSeed**

```sh
git clone https://github.com/Jayshil06/CodeSeed.git
cd CodeSeed
```

**2. Install it**

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

macOS or Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The install downloads PyTorch, so it can take a few minutes.

**3. Start it with the sample files**

```sh
codeseed --root samples
```

The first start downloads the [model from Hugging Face](https://huggingface.co/jayshil06/CodeSeed-1) (about 47 MB). After that, CodeSeed works offline.

To use it on your own code, open your project folder in the same terminal and run `codeseed`. In a new terminal, activate `.venv` again first.

## Try it

Type a request in plain English, or use a command.

| Type this | What happens |
| --- | --- |
| `implement binary search` | Writes a Python function |
| `build a student CRUD API with name and email` | Drafts a small FastAPI app |
| `/read maths.py` | Shows a file |
| `/fix maths.py divide` | Suggests a fix for one function |
| `/save search.py` | Saves the last answer |
| `/undo` | Reverses the last saved change |
| `/help` | Lists every command |
| `/quit` | Closes CodeSeed |

CodeSeed shows you each change and asks before saving. It never runs the code it writes.

**Handy keys:** **Tab** completes commands and file names. **Up** brings back earlier requests. **Alt+V** reads text from a copied image. **Ctrl+C** stops the current task.

## Common problems

| Problem | Fix |
| --- | --- |
| PowerShell says running scripts is disabled | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `codeseed` is not recognized | Activate `.venv` again, as in step 2 |
| The model does not download | Check your internet connection and start `codeseed` again |
| Reading images fails on macOS or Linux | Install Tesseract with English data. On Linux, also install `wl-clipboard` or `xclip` |

## Good to know

CodeSeed is an experimental model for small Python tasks. Keep requests short and check every answer before you use it. The [training guide](docs/training.md) covers how the model works, its test scores and how to train it on your own examples.

## Contributing

Bug reports, ideas and pull requests are welcome. Start with the [contribution guide](CONTRIBUTING.md) or [open an issue](https://github.com/Jayshil06/CodeSeed/issues/new). If you like CodeSeed, give it a ⭐ on GitHub.

## License

[MIT](LICENSE). Bundled third-party material keeps its own licenses, listed in the [third-party notices](THIRD_PARTY.md).

---

Developed by **[Jayshil](https://github.com/Jayshil06)**.
