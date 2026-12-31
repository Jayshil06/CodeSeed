# How the CodeSeed CLI is built

CodeSeed is a flat Python package, like Aider and llm. It has 24 modules and about 4,000 lines. This page shows where each part lives, how a request travels through them, and how the design compares with popular coding CLIs.

## Modules

| Area | Module | What it does |
| --- | --- | --- |
| Entry point | `cli.py` | Parses the command line, asks before the model download, and runs the chat loop or one request |
| Commands | `commands.py` | The help text, the list of commands and the aliases that turn plain requests such as "fix add in maths.py" into commands |
| Session | `assistant.py` | Holds the session's state (the last answer, its sources, the file in focus) and one handler per command. Every file change is shown as a diff and needs a yes |
| Answers | `answer.py` | Decides who answers a request: the Python docs, the API templates or the Transformer. Adds references for models trained to use them, and a tested solution from the reference pack when the model has no answer it trusts |
| Safety | `safety.py` | Refuses harmful requests before any model runs, and holds the patterns for secrets |
| Model | `neural.py`, `transformer.py` | The CodeSeed Transformer: generation, its confidence and the checks a draft must pass before it is shown |
| CodeSeed 1.3 | `qwen.py`, `chat.py` | Runs the Qwen3-based model from its standard Hugging Face files, written from the published architecture with no transformers library; the conversation format that training also uses, the read-only tools and the turn loop |
| Helper models | `language.py`, `engine.py`, `features.py`, `program.py` | The small model that recognizes the type of request, the earlier decoder and the FastAPI program templates |
| References | `tools.py` | Searches the reference pack (SQLite FTS5), cleans every reference before the model or the terminal sees it, builds the prompt and notices copied lines |
| Research | `research.py`, `net.py` | When the model is unsure: the official docs' own indexes, matched locally, and the matching pages. With the daily update check (`update.py`), the only network use besides the model download |
| Lookups | `reference.py`, `references.py` | The Python docs and the CodeSeed 1.1 example index |
| Code skills | `skills.py` | Language detection, code checks, explanations and repairs |
| Terminal | `editor.py`, `ui.py`, `paste.py`, `ocr.py`, `workspace.py` | The line editor, output, pasted images, text from images and file access that stays inside the project |
| Model files | `assets.py` | The models on offer, their pinned Hugging Face commits and the downloads |

Importing `codeseed.cli` loads no PyTorch and no network code, so the CLI starts in a fraction of a second. `test_structure.py` checks this, and that every command in the help has a handler.

## A request, step by step

1. `cli.main()` reads a line and passes it to `Session.route()`. In an interactive terminal the model loads in the background while you type.
2. `commands.translate()` turns aliases into commands. Commands go to their handler.
3. `answer.respond()` checks the request with `safety.check_safety()`. A request for code in any language goes straight to the Transformer. The small intent model sorts the rest:
   - a docs question that names one Python object, such as `str.split`, gets that object's documentation without loading the Transformer;
   - an API request with its fields gets a FastAPI app from the templates;
   - a greeting gets a short reply;
   - everything else goes to the Transformer.
4. `answer.draft()` adds references when the model was trained to use them, asks `Neural.propose()` for a draft and checks it. If no draft is trusted, a tested solution to a similar task from the reference pack can stand in, with its source and license.
5. The session prints the note, the code and its sources. `/save` shows the change as a diff and asks before writing.

With CodeSeed 1.3 selected, step 3 and 4 work differently. `Session.converse()` checks the request with `safety.check_safety()`, adds up to two examples from the reference pack to a code request, and passes it to `chat.Conversation.ask()`, which keeps the conversation, so a follow-up such as "make it faster" works:

1. The model reads the conversation in `chat.encode()`'s format. Text from you, from files and from tools passes through `Text.plain()`, which breaks control tokens apart, so a file can't end a message or fake a tool call.
2. The answer streams to the terminal as it grows. If it is a tool call (`list_files`, `read_file`, `search_files` or `search_docs`), the session shows it, `chat.Tools` runs it through the workspace, which keeps every path inside the project and skips secret files, and the model reads the result and continues. `search_docs` runs only when research is allowed. After 4 rounds of calls the model must answer.
3. The last code block becomes the answer that `/save` saves, and examples or docs it used are listed with their licenses. `/fix` and `/new` save that block after showing the diff, and `/clear` starts a new conversation.

## Compared with popular coding CLIs

| Concern | Aider | llm | Gemini CLI | Codex CLI | CodeSeed |
| --- | --- | --- | --- | --- | --- |
| Commands | a `cmd_*` method each, its docstring is the help | click decorators | one `SlashCommand` object per file | an enum with descriptions | the help text plus a table of handlers, kept in step by a test |
| Modes | chat, or one message | one prompt, or chat | terminal UI, or headless | terminal UI, or `exec` | chat, or `codeseed "request"` |
| Model | many providers | plugins | Gemini | several providers | one local model, pinned to a Hugging Face commit |
| Tool calls | text edit blocks | JSON tool calls | tools the model calls, with a scheduler | tools the model calls, in a sandbox | the CLI decides: a search of the local reference pack, and of the official docs when the model is unsure |
| Approval | asks before edits | asks before tools | allow, deny or ask rules | approval policy | a diff and a yes for every write, and it never runs code |
| Network | model API | model API | model API and web fetch | model API and web search | none, except the model download, docs research after a yes, and a daily update check |
| Distribution | PyPI and an installer | PyPI | npm | npm with compiled programs | PyPI, and an npm launcher that creates a virtual environment |

The differences follow from the model. At 111 million parameters and a 1,024-token context, CodeSeed is too small to write reliable JSON tool calls or to run a long agent loop, so the program decides when to look something up, and the model does what it is good at: writing a short function and scoring how sure it is. Plugin systems, MCP, layered configuration and sandboxes for running code were left out on purpose: CodeSeed has one model, no settings file, and never runs the code it writes.
