"""Confine operations to visible project text files in a trusted local workspace."""

import codecs
import difflib
import ntpath
import os
import stat
import tempfile
import unicodedata
from pathlib import Path, PureWindowsPath

MAX_BYTES = 256 * 1024
OUTSIDE = (
    "Use a path inside this project, such as src/example.py. "
    "For files in another folder, start codeseed there or use --root."
)
SKIP = {"node_modules", "venv", "__pycache__", "dist", "build", "vendor", "target"}
SECRET = {"credentials", "secrets", "passwords", "id_rsa", "id_ed25519", "private_key", "token"}
EXTENSIONS = {
    ".py",
    ".pyi",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".cs",
    ".csproj",
    ".sln",
    ".css",
    ".html",
    ".sql",
    ".toml",
    ".xml",
    ".yml",
    ".yaml",
    ".ini",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".rb",
    ".sh",
    ".csv",
    ".php",
    ".hpp",
    ".cc",
    ".bash",
    ".kt",
    ".swift",
}


def visible(text):
    # Strip terminal control codes, including escapes embedded in a file or name.
    return "".join(
        c if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf", "Cs") else "?" for c in text
    )


def check_text(text):
    if len(text.encode("utf8")) > MAX_BYTES or "\0" in text:
        raise ValueError("Choose a UTF-8 text file up to 256 KiB.")
    if visible(text.replace("\r\n", "\n")) != text.replace("\r\n", "\n"):
        raise ValueError("The file contains hidden control characters. I left it alone.")


def decode(raw):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Choose a UTF-8 text file up to 256 KiB.") from exc
    check_text(text)
    if "\r\n" in text and "\n" in text.replace("\r\n", ""):
        raise ValueError("The file mixes line endings. Normalize them before editing.")
    return text.replace("\r\n", "\n")


def linked(path):
    if path.is_symlink():
        return True
    attrs = getattr(path.lstat(), "st_file_attributes", 0) if path.exists() else 0
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Select a project directory with --root.")
        self.last = None

    def path(self, name, folder=False, *, image=False):
        if not name or "\n" in name or visible(name) != name or ":" in name or "\t" in name:
            raise ValueError(OUTSIDE)
        part = Path(name.replace("\\", "/"))
        if part.anchor or (not part.parts and not folder):
            raise ValueError(OUTSIDE)
        path = self.root
        for item in part.parts:
            low = item.lower()
            if (
                low.startswith(".")
                or low in SKIP
                or low.endswith((" ", "."))
                or (
                    ntpath.isreserved(item)
                    if hasattr(ntpath, "isreserved")
                    else PureWindowsPath(item).is_reserved()
                )
                or low.split(".")[0] in SECRET
                or low in {"package-lock.json", "pipfile.lock"}
            ):
                raise ValueError("That path is excluded. Choose a visible project source file.")
            path /= item
            if linked(path):
                raise ValueError("I do not follow symlinks or directory junctions.")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("The path leaves this project.")
        if not folder:
            if (
                not image
                and path.suffix.lower() not in EXTENSIONS
                and path.name.lower()
                not in {
                    "makefile",
                    "dockerfile",
                }
            ):
                raise ValueError("Choose a supported text file, for example .py, .md or .json.")
            if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
                raise ValueError("Choose a regular file without other hard links.")
        return path

    def files(self, folder=".", *, images=()):
        base = self.path(folder, True)
        if not base.is_dir():
            raise ValueError("That folder does not exist.")
        for parent, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".") and d.lower() not in SKIP and not linked(Path(parent) / d)
            )
            for name in sorted(names):
                rel = (Path(parent) / name).relative_to(self.root).as_posix()
                try:
                    self.path(rel, image=Path(name).suffix.lower() in images)
                except (ValueError, OSError):
                    continue
                yield rel

    def snapshot(self, name):
        path = self.path(name)
        if not path.exists():
            return None
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("The file exceeds 256 KiB. Select a smaller file.")
        decode(raw)
        return raw

    def read(self, name):
        raw = self.snapshot(name)
        if raw is None:
            raise ValueError(f"I couldn't find {name}. Use /files to check its path.")
        return decode(raw)

    def commit(self, name, before, after, confirm, undo=False):
        if before == after:
            return "The file already matches. Nothing changed."
        old = decode(before or b"")
        new = decode(after or b"")
        delta = difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=name if before is not None else "/dev/null",
            tofile=name if after is not None else "/dev/null",
            lineterm="",
        )
        preview = "\n".join(delta) or f"{name} (empty file or line endings only)"
        if not confirm(visible(preview)):
            return "I left the project unchanged."
        if self.snapshot(name) != before:
            raise ValueError("That file changed after the preview. Please read it again.")
        path = self.path(name)
        if after is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path = self.path(name)
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    stream.write(after)
                    stream.flush()
                    os.fsync(stream.fileno())
                if before is not None:
                    temp.chmod(stat.S_IMODE(path.stat().st_mode) & 0o777)
                    if self.snapshot(name) != before:
                        raise ValueError("The file changed. I stopped before replacing it.")
                    temp.replace(path)
                else:
                    # Temporary files are private. Give a new file the usual permissions.
                    mask = os.umask(0)
                    os.umask(mask)
                    temp.chmod(0o666 & ~mask)
                    # Exclusive creation avoids overwriting a newly appeared file.
                    try:
                        os.link(temp, path)
                    except FileExistsError:
                        raise
                    except OSError:
                        with path.open("xb") as stream:
                            stream.write(after)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        self.last = None if undo else (name, after, before)
        return f"I restored the previous state of {name}." if undo else f"I saved {name}."

    def write(self, name, source, confirm, before):
        check_text(source)
        raw = before or b""
        if b"\r\n" in raw:
            source = source.replace("\n", "\r\n")
        output = (codecs.BOM_UTF8 if raw.startswith(codecs.BOM_UTF8) else b"") + source.encode(
            "utf8"
        )
        if len(output) > MAX_BYTES:
            raise ValueError("The new file exceeds the 256 KiB limit.")
        return self.commit(name, before, output, confirm)

    def undo(self, confirm):
        if not self.last:
            return "There is no change to undo in this session."
        return self.commit(*self.last, confirm, undo=True)
