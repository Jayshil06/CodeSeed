"""Clipboard access on explicit key presses only. Never put clipboard data in commands."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .ocr import MAX_IMAGE, SIGNATURES
from .workspace import MAX_BYTES, visible

_WINDOWS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$data = [System.Windows.Forms.Clipboard]::GetDataObject()
if ($null -eq $data) { exit 10 }
$out = [Console]::OpenStandardOutput()
"""
_WINDOWS_TEXT = r"""
$text = $data.GetData([System.Windows.Forms.DataFormats]::UnicodeText)
if (-not $text) { exit 10 }
$bytes = [Text.Encoding]::UTF8.GetBytes([string]$text)
if ($bytes.Length -gt 262144) { exit 11 }
$out.Write($bytes, 0, $bytes.Length)
"""
_WINDOWS_IMAGE = r"""
$png = $data.GetData('PNG')
if ($png -is [System.IO.MemoryStream]) {
    if ($png.Length -gt 20971520) { exit 11 }
    $png.WriteTo($out)
} else {
    $bitmap = $data.GetData([System.Windows.Forms.DataFormats]::Bitmap)
    if ($bitmap -is [System.Drawing.Image]) {
        if ([double]$bitmap.Width*$bitmap.Height -gt 32000000) { exit 11 }
        $buffer = [System.IO.MemoryStream]::new()
        $bitmap.Save($buffer,[System.Drawing.Imaging.ImageFormat]::Png)
        if ($buffer.Length -gt 20971520) { exit 11 }
        $buffer.WriteTo($out)
    } elseif ($data.GetDataPresent([System.Windows.Forms.DataFormats]::FileDrop)) {
        $paths = $data.GetData([System.Windows.Forms.DataFormats]::FileDrop)
        if ($paths.Count -ne 1) { exit 10 }
        $path = [string]$paths[0]
        if ($path -notmatch '^[a-zA-Z]:\\.*\.(png|jpe?g|bmp|tiff?)$') { exit 10 }
        $file = [System.IO.File]::OpenRead($path)
        if ($file.Length -gt 20971520) { exit 11 }
        $file.CopyTo($out)
    } else { exit 10 }
}
"""


def _command(image):
    if sys.platform == "win32":
        ps = (
            Path(os.environ.get("SystemRoot", r"C:\Windows"))
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        script = _WINDOWS + (_WINDOWS_IMAGE if image else _WINDOWS_TEXT)
        return [str(ps), "-STA", "-NoProfile", "-NonInteractive", "-Command", script]
    if sys.platform == "darwin":
        if image:
            return ["/usr/bin/osascript", "-e", "return the clipboard as «class PNGf»"]
        return ["/usr/bin/pbpaste"]
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        return ["wl-paste", "--no-newline", "--type", "image/png" if image else "text"]
    if shutil.which("xclip"):
        return [
            "xclip",
            "-selection",
            "clipboard",
            "-out",
            "-target",
            "image/png" if image else "UTF8_STRING",
        ]
    raise ValueError("Install wl-clipboard on Wayland or xclip on X11 to read the clipboard.")


def clipboard(image):
    try:
        result = subprocess.run(
            _command(image), stdin=subprocess.DEVNULL, capture_output=True, timeout=10
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ValueError("The clipboard is unavailable. Copy again and retry.") from exc
    data = result.stdout
    if result.returncode == 11 or len(data) > (MAX_IMAGE if image else MAX_BYTES):
        raise ValueError("The clipboard content is too large. Try a smaller selection.")
    if result.returncode or not data:
        raise ValueError("Copy a screenshot or image first." if image else "Copy some text first.")
    if not image:
        return clean_text(data.decode("utf8", errors="replace"))
    if sys.platform == "darwin":
        try:
            value = data.decode().strip()
            data = bytes.fromhex(value.removeprefix("«data PNGf").removesuffix("»"))
        except ValueError as exc:
            raise ValueError("Copy the image itself or take a screenshot.") from exc
    if not any(data.startswith(magic) for magic in SIGNATURES.values()):
        raise ValueError("Copy a PNG, JPEG, BMP or TIFF image.")
    return data


def clean_text(text):
    if len(text.encode("utf8", errors="replace")) > MAX_BYTES:
        raise ValueError("Paste at most 256 KiB at once.")
    return visible(text.replace("\r\n", "\n").replace("\r", "\n"))
