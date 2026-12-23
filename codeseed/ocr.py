"""Read local image bytes with an offline system OCR engine, without a shell."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .workspace import visible

MAX_IMAGE = 20 * 1024 * 1024
SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".bmp": (b"BM",),
    ".tiff": (b"II*\0", b"MM\0*"),
    ".tif": (b"II*\0", b"MM\0*"),
}

# This script is fixed. Paths, user input and recognized text never enter the command.
# Stream bytes over stdin to avoid temporary copies of sensitive images.
_WINDOWS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Foundation,ContentType=WindowsRuntime]
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Wait-OcrResult($Operation, [type]$ResultType) {
    $task = $method.MakeGenericMethod($ResultType).Invoke($null,@($Operation))
    $task.GetAwaiter().GetResult()
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) { exit 12 }
$memory = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForWrite($memory)
[Console]::OpenStandardInput().CopyTo($stream)
$stream.Flush()
$memory.Seek(0)
$decoder = Wait-OcrResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($memory)) ([Windows.Graphics.Imaging.BitmapDecoder])
$size = [Math]::Max($decoder.PixelWidth,$decoder.PixelHeight)
if ([double]$decoder.PixelWidth*$decoder.PixelHeight -gt 32000000 -or $size -gt [Windows.Media.Ocr.OcrEngine]::MaxImageDimension) {exit 13}
$scale = if ($size -le 400) {2} else {1}
$transform = [Windows.Graphics.Imaging.BitmapTransform]::new()
$transform.ScaledWidth = $decoder.PixelWidth * $scale
$transform.ScaledHeight = $decoder.PixelHeight * $scale
$op = $decoder.GetSoftwareBitmapAsync(
    [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
    [Windows.Graphics.Imaging.BitmapAlphaMode]::Ignore, $transform,
    [Windows.Graphics.Imaging.ExifOrientationMode]::RespectExifOrientation,
    [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage)
$bitmap = Wait-OcrResult $op ([Windows.Graphics.Imaging.SoftwareBitmap])
$result = Wait-OcrResult ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
foreach ($line in $result.Lines) { [Console]::WriteLine($line.Text) }
"""


def run_engine(args, raw):
    try:
        return subprocess.run(args, input=raw, capture_output=True, timeout=45, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("OCR timed out. Try a smaller or cropped image.") from exc
    except OSError as exc:
        raise ValueError("I couldn't start the local OCR tool. Check its installation.") from exc


def recognize(raw):
    if sys.platform == "win32":
        ps = (
            Path(os.environ.get("SystemRoot", r"C:\Windows"))
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        result = run_engine(
            [str(ps), "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SCRIPT], raw
        )
        if result.returncode == 12:
            raise ValueError(
                "No OCR language is available. Install the OCR language feature for your Windows language."
            )
        if result.returncode == 13:
            raise ValueError(
                "Image too large for Windows OCR. Use at most 32 megapixels and 10,000 pixels per side."
            )
    else:
        executable = shutil.which("tesseract")
        if not executable:
            raise ValueError(
                "Install Tesseract with English language data and put tesseract on PATH to read images."
            )
        result = run_engine([executable, "stdin", "stdout", "-l", "eng"], raw)
    if result.returncode:
        raise ValueError(
            "OCR couldn't decode this image. Check your OCR installation or try a standard PNG or JPEG."
        )
    text = (
        result.stdout.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "")
    )
    # Page breaks from Tesseract should not become terminal control codes.
    text = visible(text.replace("\f", "\n")).strip("\n")
    if not text.strip():
        raise ValueError(
            "I couldn't detect any text. Try a clearer, upright image or a tighter crop."
        )
    return text


def extract(workspace, name):
    if Path(name).is_absolute():
        try:
            name = str(Path(name).relative_to(workspace.root))
        except ValueError as exc:
            raise ValueError(
                "The image is outside this project. Start CodeSeed with --root set to its folder."
            ) from exc
    path = workspace.path(name, image=True)
    signatures = SIGNATURES.get(path.suffix.lower())
    if not signatures:
        raise ValueError("Choose a PNG, JPG, JPEG, BMP or TIFF image.")
    if not path.is_file():
        raise ValueError(f"I couldn't find {name}. Check the image path.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_IMAGE + 1)
    if len(raw) > MAX_IMAGE:
        raise ValueError("Please choose an image no larger than 20 MiB.")
    if not raw.startswith(signatures):
        raise ValueError("This file's contents do not match its image extension.")
    return recognize(raw)
