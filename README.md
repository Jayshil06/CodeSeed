# 🍃 CodeSeed

[![Release](https://img.shields.io/github/v/release/Jayshil06/CodeSeed)](https://github.com/Jayshil06/CodeSeed/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Jayshil06/CodeSeed/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://github.com/Jayshil06/CodeSeed/blob/main/pyproject.toml)

A small coding assistant for your terminal. It writes short Python code, with experimental support for JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell, and it runs on your own computer. The command is `codeseed`. No account, API key or cloud service needed.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.10 or newer on Windows, Linux or a Mac with Apple silicon. PyTorch no longer makes builds for Intel Macs, and on Windows on Arm you need the x64 version of Python. Install CodeSeed with pip:

```sh
pip install codeseed
```

On Linux, install the CPU build of PyTorch first, which skips several GB of GPU libraries that CodeSeed doesn't use: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. If you installed CodeSeed 1.0 from source, run `pip uninstall codeseed-local` first.

Or with npm, which keeps CodeSeed and its Python packages in their own folder, `~/.codeseed`:

```sh
npm install -g codeseed-cli
```

The npm package is `codeseed-cli`. The npm package called `codeseed` is a different tool.

pip installs PyTorch along with CodeSeed, and npm installs it the first time you run `codeseed`, so either way the first setup can take a few minutes. Then open your project folder in a terminal and start CodeSeed:

```sh
codeseed
```

The first start asks before it downloads the [model from Hugging Face](https://huggingface.co/jayshil06/CodeSeed-1) (about 245 MB). Answer `y` and CodeSeed works offline after that. Answer `n` and nothing is downloaded; file commands such as `/read` still work, and CodeSeed asks again the next time you start it. In scripts and CI, `codeseed --yes` downloads it without asking.

**Windows says `codeseed` is not recognized?** pip put the command in a Python `Scripts` folder that is not on your PATH. Run `python -m codeseed` instead; it prints the folder to add to PATH. Or install with npm, which sets up the command for you, or with [pipx](https://pipx.pypa.io): `python -m pip install --user pipx`, `python -m pipx ensurepath`, open a new terminal, then `pipx install codeseed`.

To keep PyTorch apart from your other Python projects, install with pip inside a [virtual environment](https://docs.python.org/3/library/venv.html).

**From source:** run `git clone https://github.com/Jayshil06/CodeSeed.git`, then `python -m pip install .` inside the `CodeSeed` folder. `codeseed --root samples` opens the sample files there.

## Try it

Type a request in plain English, or use a command.

| Type this | What happens |
| --- | --- |
| `implement binary search` | Writes a Python function |
| `/raw reverse a string in Rust` | Shows an unchecked draft in another language |
| `build a student CRUD API with name and email` | Drafts a small FastAPI app |
| `/read maths.py` | Shows a file |
| `/fix maths.py divide` | Suggests a fix for one Python function |
| `/save search.py` | Saves the last answer |
| `/undo` | Reverses the last saved change |
| `/model` | Shows the model in use. CodeSeed 1.1 is the default and, for now, the only one |
| `/help` | Lists every command |
| `/quit` | Closes CodeSeed |

CodeSeed shows you each change and asks before saving. It never runs the code it writes.

**Handy keys:** **Tab** completes commands and file names. **Up** brings back earlier requests. **Alt+V** reads text from a copied image. **Ctrl+C** stops the current task.

## Common problems

| Problem | Fix |
| --- | --- |
| PowerShell says running scripts is disabled | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `codeseed` is not recognized | Run `python -m codeseed`, which shows the folder to add to PATH. Or open a new terminal and activate your virtual environment if you used one |
| The model does not download | Start `codeseed` again, answer `y` when it asks, and check your internet connection |
| Reading images fails on macOS or Linux | Install Tesseract with English data. On Linux, also install `wl-clipboard` or `xclip` |

## Uninstall

Run `pip uninstall codeseed`, or `npm uninstall -g codeseed-cli` and then delete the `.codeseed` folder in your home folder. The model stays in the Hugging Face cache, in `.cache/huggingface/hub/models--jayshil06--CodeSeed-1` in your home folder. Delete that folder to remove it too.

## Good to know

CodeSeed 1.1 is an experimental model for small coding tasks. Python answers are checked before you see them. In the other languages the model writes code in the right style, but its logic is often wrong. CodeSeed shows those drafts only when the model is very confident, which is rare; `/raw` shows every draft, unchecked. Keep requests short and check every answer before you use it. The [training guide](https://github.com/Jayshil06/CodeSeed/blob/main/docs/training.md) covers how the model works, its test scores and how to train it on your own examples.

## Contributing

Bug reports, ideas and pull requests are welcome. Start with the [contribution guide](https://github.com/Jayshil06/CodeSeed/blob/main/CONTRIBUTING.md) or [open an issue](https://github.com/Jayshil06/CodeSeed/issues/new). If you like CodeSeed, give it a ⭐ on GitHub.

## License

[MIT](https://github.com/Jayshil06/CodeSeed/blob/main/LICENSE). Bundled third-party material keeps its own licenses, listed in the [third-party notices](https://github.com/Jayshil06/CodeSeed/blob/main/THIRD_PARTY.md).

---

Developed by **[Jayshil](https://github.com/Jayshil06)**.
