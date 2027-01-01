"""Command-line entry point: options, the one-time model download and the request loop."""

import argparse
import sys
from pathlib import Path

from . import __version__, assets, settings, ui, update
from .assistant import Session
from .commands import COMMANDS
from .ocr import extract
from .ui import say
from .workspace import Workspace, visible


def command():
    """The command that starts CodeSeed with the selected model."""
    return "codeseed" if assets.selected == assets.DEFAULT else f"codeseed --model {assets.selected}"


def consent(model, assume=False):
    """Ask before the one-time model download. Anything but yes declines."""
    if assume:
        return True
    size = assets.SIZES[assets.selected]
    note = f"{model} isn't installed yet. It needs up to {size} and runs on your computer. Cloud plans are coming soon."
    if sys.stdout.isatty():
        say(note, ui.ICON)
    else:
        print(note, file=sys.stderr)
    # The question goes to stderr, so an answer redirected to a file holds only the answer.
    print(f"Do you want to install {model} from Hugging Face? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        reply = input()
    except (EOFError, KeyboardInterrupt):
        print(f"\nTo install it without being asked, run {command()} --yes.", file=sys.stderr)
        return False
    return reply.strip().lower() in ("y", "yes")


def build_parser():
    # Python 3.14 would otherwise show the script's full path as the program name.
    parser = argparse.ArgumentParser(prog="codeseed", description="CodeSeed | local coding assistant")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--raw", action="store_true", help="send prompts directly to the Transformer"
    )
    parser.add_argument("--root", type=Path, help="project folder (default: current directory)")
    parser.add_argument(
        "--model", choices=list(assets.MODELS), help="model to use (default: the one /model chose last)"
    )
    parser.add_argument(
        "--ocr", type=Path, metavar="IMAGE", help="print text from one local image and exit"
    )
    parser.add_argument(
        "--yes", action="store_true", help="download the model without asking, for scripts and CI"
    )
    parser.add_argument(
        "prompt", nargs="*", help="one request, or omit to start an interactive session"
    )
    return parser


def prepare_model(opts):
    """Download the model once, with consent. Returns an exit code if the program should stop."""
    if assets.ready():
        return None
    model = assets.MODELS[assets.selected][0]
    if not consent(model, opts.yes):
        again = getattr(opts, "again", f"Run {command()} again")
        say(f"{model} was not installed. {again} when you want to install it.", "•")
        # File commands and /help still work. A request that needs the model says how to install it.
        assets.offline = f"{model} isn't installed. Run {command()} again and answer y, or run {command()} --yes."
        return None
    print(f"Downloading the model files, up to {assets.SIZES[assets.selected]}. This happens once.", file=sys.stderr)
    try:
        with ui.working("Downloading the model"):
            assets.download()
    except KeyboardInterrupt:
        return 130
    except ValueError as err:
        # File commands still work offline. A single request reports its own error.
        if not opts.prompt:
            say(err, "✗", "error")
    return None


def main(argv=None):
    parser = build_parser()
    opts = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if opts.ocr is not None:
            if opts.prompt:
                parser.error("Use --ocr with an image path only.")
            image = opts.ocr.expanduser()
            if opts.root is None:
                root, name = image.parent, image.name
            else:
                root, name = opts.root, str(image)
            say(extract(Workspace(root), name))
            return 0
        saved = settings.load().get("model")
        assets.choose(opts.model or (saved if saved in assets.MODELS else assets.DEFAULT))
        session = Session(opts.root or Path.cwd(), interactive=not opts.prompt)
        session.raw_mode = opts.raw
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if not opts.prompt:
        if sys.stdin.isatty() and sys.stdout.isatty():
            from .editor import Editor, Suggest

            session.editor = Editor(Suggest(COMMANDS, session.ws.files, session.model_options),
                                    status=lambda: f"{assets.label()} · {session.mode.capitalize()}", switch=session.next_mode)
        mode = "Raw Transformer" if opts.raw else "Local coding assistant"
        ui.banner(__version__, mode, session.ws.root, assets.label())
        if session.editor and (news := update.notice(__version__)):
            say(news, "↑")
    stop = prepare_model(opts)
    if stop is not None:
        return stop
    # Declining a download falls back to a model that is already installed.
    if assets.offline and (other := next((k for k in assets.MODELS if assets.ready(k)), None)):
        assets.choose(other)
        assets.offline = ""
        say(f"Using {assets.MODELS[other][0]}, which is installed. /model switches models.", ui.ICON)
    if session.editor and assets.ready():
        session.preload()  # while the first request is typed
    while True:
        images = []
        try:
            if session.editor:
                line, images = session.editor.read()
            else:
                line = " ".join(opts.prompt) if opts.prompt else input(ui.PROMPT)
        except (KeyboardInterrupt, EOFError):
            say("\nSession closed.")
            break
        try:
            if images:
                session.read_images(images, line)
            elif opts.raw and opts.prompt:
                session.raw(line)
            elif session.route(line) is False:
                say("Session closed.", ui.ICON)
                break
        except KeyboardInterrupt:
            if opts.prompt:
                return 130
            say("\nStopped. Use /quit to close the session.")
        except (ValueError, OSError, RecursionError) as err:
            if opts.prompt:
                print(visible(str(err)), file=sys.stderr)
                return 1
            say(err, "✗", "error")
        if opts.prompt:
            break
    return 0
