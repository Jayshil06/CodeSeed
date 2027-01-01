# 🍃 CodeSeed

[![Release](https://img.shields.io/github/v/release/Jayshil06/CodeSeed)](https://github.com/Jayshil06/CodeSeed/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Jayshil06/CodeSeed/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://github.com/Jayshil06/CodeSeed/blob/main/pyproject.toml)

A small coding assistant for your terminal that runs on your own computer. Ask it coding questions in plain English, follow up on its answers, and let it read the files of your project. It writes Python best, and also JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell. The command is `codeseed`. No account, API key or cloud service needed.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.10 or newer on Windows, Linux or a Mac with Apple silicon. Every release is install-tested on Windows and Linux; Macs aren't tested, so please report any problem you hit there. PyTorch no longer makes builds for Intel Macs, and on Windows on Arm you need the x64 version of Python. Install CodeSeed with pip:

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

The first start asks before it downloads the [model from Hugging Face](https://huggingface.co/jayshil06/CodeSeed-1.3) and its reference pack (about 1.3 GB). It needs about 2.5 GB of memory while it runs. The earlier, smaller models are still there: CodeSeed 1.2 is up to 380 MB and CodeSeed 1.1 about 245 MB. Answer `y` and CodeSeed works offline after that. Answer `n` and nothing is downloaded; file commands such as `/read` still work, and CodeSeed asks again the next time you start it. In scripts and CI, `codeseed --yes` downloads it without asking.

**Windows says `codeseed` is not recognized?** pip put the command in a Python `Scripts` folder that is not on your PATH. Run `python -m codeseed` instead; it prints the folder to add to PATH. Or install with npm, which sets up the command for you, or with [pipx](https://pipx.pypa.io): `python -m pip install --user pipx`, `python -m pipx ensurepath`, open a new terminal, then `pipx install codeseed`.

To keep PyTorch apart from your other Python projects, install with pip inside a [virtual environment](https://docs.python.org/3/library/venv.html).

**From source:** run `git clone https://github.com/Jayshil06/CodeSeed.git`, then `python -m pip install .` inside the `CodeSeed` folder. `codeseed --root samples` opens the sample files there.

## Try it

Type a request in plain English, or use a command.

| Type this | What happens |
| --- | --- |
| `What is a list comprehension?` | Explains it; `show me one` follows up |
| `What's in calc.py?` | Reads the file from your project and answers |
| `implement binary search` | Writes a Python function |
| `/raw reverse a string in Rust` | Shows an unchecked draft in another language |
| `build a student CRUD API with name and email` | Drafts a small FastAPI app |
| `what does str.split do` | Shows the Python documentation for that name, including built-in types and modules such as `math` and `itertools` |
| `/read maths.py` | Shows a file |
| `/fix maths.py divide` | Suggests a fix for one Python function |
| `/save search.py` | Saves the last answer |
| `/undo` | Reverses the last saved change |
| `/mode auto` | Changes how CodeSeed edits: **Manual** (the default) shows each change and asks first, **Auto** applies changes inside your project at once (`/undo` reverses them), and **Plan** only reads and answers with steps. **Shift+Tab** switches between them, and the bottom bar shows the current one |
| `/context` | Shows how much of CodeSeed 1.3's memory the conversation fills |
| `/compact` | Replaces the conversation with a short summary, to make room. `/compact the login bug` keeps the summary on one topic |
| `/settings` | Every setting in one place: the model, research and update checks. In a terminal it opens a picker; `/settings NAME VALUE` changes one directly |
| `/model` | Shows or changes the model. Your choice is kept for new sessions. CodeSeed 1.3 is the default: it chats, remembers the conversation until `/clear`, and reads your project's files (about 1.3 GB). `/model codeseed-1.2` and `/model codeseed-1.1` switch to the earlier, smaller and faster models, which answer one request at a time |
| `/help` | Lists every command |
| `/quit` | Closes CodeSeed |

In Manual mode, CodeSeed shows you each change and asks before saving. It never runs the code it writes, and it only changes files inside the project folder you start it in.

**Handy keys:** **Tab** completes commands and file names. **Shift+Tab** switches the mode. **Up** brings back earlier requests. **Alt+V** reads text from a copied image. **Ctrl+C** stops the current task.

## Look things up (optional)

CodeSeed answers with the model on your computer. When it isn't confident in an answer to a Python, Rust or Go request, it can look for examples in the official docs (docs.python.org, doc.rust-lang.org and pkg.go.dev) and try again with them. The first time, it asks; your answer is remembered.

| Type this | What happens |
| --- | --- |
| `/settings research on` or `off` | Turns the docs search on or off. `/settings` shows every setting |
| `/sources` | Shows the sources behind the last answer again, with their code |

- Your request never leaves your computer. CodeSeed downloads each site's own search index, matches your request locally, and then fetches only the matching docs pages. It never sends your files.
- Only code under the license its site states is used: PSF for Python, MIT or Apache-2.0 for Rust, BSD-3-Clause for Go. Fetched code is untrusted: CodeSeed never runs it, leaves out code that holds secrets or dangerous commands, and shows its source and license under the answer.
- In an interactive session, CodeSeed also asks pypi.org once a day for the newest CodeSeed version number, and tells you at the next start when an update is out. It sends nothing else. Turn it off with `/settings updates off` or the environment variable `CODESEED_NO_UPDATE_CHECK=1`.
- With CodeSeed 1.3, the model looks up the docs itself when research is on. CodeSeed 1.2 also uses research; CodeSeed 1.1 doesn't. Indexes and pages are kept for 7 days in `.cache/codeseed/tools` in your home folder, and the setting in `.codeseed/settings.json`.

## Common problems

| Problem | Fix |
| --- | --- |
| PowerShell says running scripts is disabled | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `codeseed` is not recognized | Run `python -m codeseed`, which shows the folder to add to PATH. Or open a new terminal and activate your virtual environment if you used one |
| The model does not download | Start `codeseed` again, answer `y` when it asks, and check your internet connection |
| Reading images fails on macOS or Linux | Install Tesseract with English data. On Linux, also install `wl-clipboard` or `xclip` |

## Uninstall

Run `pip uninstall codeseed`, or `npm uninstall -g codeseed-cli` and then delete the `.codeseed` folder in your home folder. The models stay in the Hugging Face cache, in `.cache/huggingface/hub/models--jayshil06--CodeSeed-1.3` and `models--jayshil06--CodeSeed-1` in your home folder. Delete those folders to remove them too. Docs pages from research are in `.cache/codeseed` in your home folder.

## Good to know

CodeSeed 1.3, the default, is a fine-tuned version of [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), a small model: it solves far more coding tasks than 1.2, but its code is still often wrong, and it is weakest at fixing bugs in existing code. On a CPU it writes roughly 7 to 10 tokens a second on a 4-core laptop, slower than 1.2, and it leaves a core free so your computer stays responsive. CodeSeed 1.2 and 1.1 are smaller experimental models for short coding tasks; their Python answers are checked before you see them, and an answer the model is unsure of comes with a warning. In the other languages the model writes code in the right style, but its logic is often wrong. CodeSeed shows those drafts only when the model is very confident, which is rare; `/raw` shows every draft, unchecked. Keep requests short and check every answer before you use it. The [training guide](https://github.com/Jayshil06/CodeSeed/blob/main/docs/training.md) covers how the model works, its test scores and how to train it on your own examples.

## Contributing

Bug reports, ideas and pull requests are welcome. Start with the [contribution guide](https://github.com/Jayshil06/CodeSeed/blob/main/CONTRIBUTING.md) or [open an issue](https://github.com/Jayshil06/CodeSeed/issues/new). If you like CodeSeed, give it a ⭐ on GitHub.

## License

[MIT](https://github.com/Jayshil06/CodeSeed/blob/main/LICENSE). Bundled third-party material keeps its own licenses, listed in the [third-party notices](https://github.com/Jayshil06/CodeSeed/blob/main/THIRD_PARTY.md).

---

Developed by **[Jayshil](https://github.com/Jayshil06)**.
