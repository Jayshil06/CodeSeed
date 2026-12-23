"""Export a chosen local checkpoint. The zipapp requires torch and tokenizers."""

import argparse
import json
import shutil
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from codeseed.neural import load_weights

HERE = Path(__file__).resolve().parent
MAIN = r"""
import sys
from importlib.util import find_spec
if find_spec('torch') is None or find_spec('tokenizers') is None:
    raise SystemExit('CodeSeed needs PyTorch and tokenizers. Use Python 3.13 and run python -m pip install torch tokenizers==0.22.2')
from codeseed.assistant import main
raise SystemExit(main())
"""


def build(path, out):
    if out.suffix != ".pyz" or out.exists():
        raise ValueError("Choose a new .pyz file.")
    net, tok = load_weights(path)
    print(sum(p.numel() for p in net.parameters()), "Transformer parameters")
    dst = HERE / "codeseed"
    for source, target in (
        (path, dst / "transformer.pt"),
        (path.parent / "bpe.json", dst / "bpe.json"),
    ):
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    credits = [
        "Training excerpts were extracted, dedented and sometimes shortened. Historical patches show only context around the changes. Source project notices follow."
    ]
    for row in json.loads((HERE / "data/projects.json").read_text(encoding="utf8")):
        credits.append(row["url"] + "  " + row["revision"])
        for name in row["notices"]:
            credits.append(
                (HERE / "notices" / (row["name"] + "-" + name)).read_text(encoding="utf8")
            )
    (dst / "upstream.txt").write_text("\n\n".join(credits), encoding="utf8")
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("prompt-toolkit", "wcwidth"):
            pkg = distribution(name)
            for f in pkg.files or ():
                if ".." in f.parts or not f.parts:
                    continue
                if f.suffix == ".py" or f.name == "METADATA" or "licenses" in f.parts:
                    z.write(pkg.locate_file(f), f.as_posix())
        z.writestr("__main__.py", MAIN)
        z.write(HERE / "LICENSE", "LICENSE")
        # Do not package extra local checkpoints, datasets, settings or notes.
        assets = [
            "bpe.json",
            "transformer.pt",
            "weights.bin",
            "config.json",
            "language.bin",
            "language.json",
            "library.json",
            "references.jsonl",
            "upstream.txt",
            "PYTHON-LICENSE.txt",
        ]
        for f in [*sorted(dst.glob("*.py")), *(dst / name for name in assets)]:
            z.write(f, "codeseed/" + f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "codeseed.pyz")
    args = p.parse_args()
    build(args.checkpoint, args.out)
