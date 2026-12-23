# 🍃 CodeSeed

[![Release](https://img.shields.io/github/v/release/Jayshil06/CodeSeed)](https://github.com/Jayshil06/CodeSeed/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)

CodeSeed is a local terminal assistant for short Python coding and debugging tasks. Its 6.37-million-parameter Transformer and tokenizer were trained from scratch on CPU. You can compare the network's own output with the assisted CLI, review proposed file changes, and explore real Python fixes with links to their source commits.

The repository includes the inference weights. Once dependencies are installed, you can use the model without a cloud account, API key or model download.

## Quick start

Use Python 3.13 for the tested setup. Create a virtual environment and activate it with the command for your shell.

```sh
git clone https://github.com/Jayshil06/CodeSeed.git
cd CodeSeed
python -m venv .venv
```

| Shell | Activate |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

```sh
python -m pip install .
codeseed --version
codeseed --raw "fix a division by zero error"
```

Example raw output from the included weights

```python
def divide(a, b):
    # Return None for an undefined quotient.
    return a / b if b != 0 else None
```

To try the assistant on the sample files, run `codeseed --root samples`. In your own project, run `codeseed` from the folder you want to work in.

### Try a session

```text
/read maths.py
/fix maths.py divide
/raw implement binary search
/related urllib3 retry after header
/docs json.dumps
build a student CRUD API with name, email and grade
add phone and age
/save main.py
/help
/quit
```

| Feature | How it works |
| --- | --- |
| Raw model | `--raw` or `/raw PROMPT` sends a single prompt directly to the Transformer. This bypasses example search and task routing. |
| Assisted mode | The default CLI combines neural generation with local example search, syntax checks and specialist models for API drafts, field edits and numeric tasks. |
| Files | `/files`, `/find`, `/read` and `/explain` inspect a project. Use `/new`, `/fix`, `/save` or `/replace` to propose changes. Review the diff before approving. `/undo` reverses the last write in this session. |
| Prompt | **Tab** completes commands and file names. **Up** recalls requests from this session. **Ctrl+C** stops the current task or clears the line, and closes the session when the line is empty. Set `NO_COLOR=1` to turn colors off. |
| Clipboard | **Ctrl+V** pastes editable text. **Alt+V** attaches a copied image. Press Enter to extract its text locally. If your terminal intercepts Alt+V, try Escape then V. |

Windows uses local Windows OCR. macOS and Linux require Tesseract with English language data. Linux clipboard access also needs `wl-clipboard` or `xclip`. The release was tested on Windows.

## What to expect

This is an experimental model for small Python tasks. Keep prompts short and review every answer. A draft can compile yet solve the wrong problem. The CLI does not execute generated code. Use a trusted project folder and avoid secrets. The sample FastAPI application uses SQLite without authentication and is intended for fictional data.

The raw model has six layers, eight attention heads, a width of 256 and a 6,144-token byte-level vocabulary. Training used functions and historical code changes from [16 Python projects](data/projects.json), along with local coding exercises. Raw requests are independent. Prompts under 80 subword tokens most closely resemble the training setup.

On a development set of 30 rephrased Python tasks, raw generation matched 21 reference syntax trees. The assistant matched 28 of 30. On a separate sample of 25 unseen functions and 25 unseen change hunks, the raw model matched none of the complete targets exactly. These checks compare structure or text. They do not establish functional correctness or general debugging ability.

## Contributing

Contributors are welcome! Whether you're fixing a bug, improving the docs, or adding a feature, I'd love to see your work.

1. [Fork CodeSeed](https://github.com/Jayshil06/CodeSeed/fork) and create a branch in your fork.
2. Make your changes and run the tests below.
3. [Open a pull request](https://github.com/Jayshil06/CodeSeed/compare) against `Jayshil06/CodeSeed:main`. Explain what changed and how you tested it.

See the [contribution guide](CONTRIBUTING.md) for the Git commands and review process. You can also [report a bug or suggest a feature](https://github.com/Jayshil06/CodeSeed/issues/new).

If you like CodeSeed, please give it a ⭐ **[star on GitHub](https://github.com/Jayshil06/CodeSeed)** to help others discover it.

### Run the tests

```sh
python -m pip install ".[test]"
python -m unittest discover -v
```

Two checks require the locally reconstructed project corpus. See the [training and evaluation guide](docs/training.md) to prepare the data, train with your own examples and build a standalone zip application. The [first release](https://github.com/Jayshil06/CodeSeed/releases/tag/v1.0.0) also includes installable artifacts.

## License

Original CodeSeed code is available under the [MIT License](LICENSE). The bundled Python documentation and upstream code excerpts retain their respective licenses. See [third-party notices](THIRD_PARTY.md).

---

Developed by **[Jayshil](https://github.com/Jayshil06)**.
