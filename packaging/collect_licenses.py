"""Gathers the licence texts of everything the packaged app carries into one folder.

    python packaging/collect_licenses.py build/licenses

The Python packages bring their own files. The libraries inside them that do not are covered by
packaging/licenses. The table that explains it all is docs/THIRD_PARTY.md.
"""

from __future__ import annotations

import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = ("PySide6-Essentials", "av", "numpy", "scipy", "wgpu", "sounddevice", "pyinstaller")
LICENCE_FILE = re.compile(r"(licen[cs]e|copying|copyright|notice|authors)", re.I)


def runtime_packages() -> list[str]:
    """The packages the app needs, and what those need in turn."""
    seen: dict[str, None] = {}
    todo = list(RUNTIME)
    while todo:
        name = re.sub(r"[-_.]+", "-", todo.pop(0)).lower()
        if name in seen:
            continue
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        seen[name] = None
        if name != "pyinstaller":  # only its small start program is shipped, not what it runs on
            todo += [re.match(r"[\w.-]+", r)[0] for r in requires if "extra ==" not in r]
    return list(seen)


def licence_name(meta) -> str:
    text = meta.get("License-Expression") or meta.get("License") or ""
    if not text or len(text) > 120:
        text = "; ".join(c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License"))
    return text or "see its files"


def collect(out: Path) -> list[str]:
    """Write the folder and return one line for each package."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE / "licenses", out)
    lines = []
    for name in runtime_packages():
        dist = metadata.distribution(name)
        dest = out / "python-packages" / f"{name}-{dist.version}"
        found = 0
        for f in dist.files or []:
            in_meta = ".dist-info" in f.parts[0]
            if in_meta and "sboms" not in f.parts and LICENCE_FILE.search("/".join(f.parts[1:])) and f.locate().is_file():
                rel = Path(*(p for p in f.parts[1:] if p != "licenses"))
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f.locate(), dest / rel)
                found += 1
        where = f"{found} file{'s' if found != 1 else ''} in python-packages/{dest.name}" if found else "text in texts/"
        lines.append(f"{name} {dist.version}: {licence_name(dist.metadata)} ({where})")
    py = Path(sys.base_prefix)
    for f in (py / "LICENSE.txt", py / "LICENSE", Path(metadata.__file__).parents[2] / "LICENSE.txt",
              Path(f"/usr/share/doc/python{sys.version_info[0]}.{sys.version_info[1]}/copyright")):
        if f.is_file():
            shutil.copyfile(f, out / "python-packages" / "python.txt")
            break
    lines.insert(0, f"python {sys.version.split()[0]}: PSF-2.0 (https://docs.python.org/3/license.html)")
    (out / "PACKAGES.txt").write_text("Packed with this copy of Splicewell:\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    guide = HERE.parent / "docs" / "THIRD_PARTY.md"
    if guide.is_file():
        shutil.copyfile(guide, out / "THIRD_PARTY.md")
    return lines


if __name__ == "__main__":
    print("\n".join(collect(Path(sys.argv[1] if len(sys.argv) > 1 else "build/licenses"))))
