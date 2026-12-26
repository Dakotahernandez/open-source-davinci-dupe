import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from splicewell.effects import BUILTIN
from splicewell.ui.pages import PANELS

ROOT = Path(__file__).resolve().parents[1]


def test_everything_loaded_by_name_is_inside_the_package():
    """The spec packs every module under splicewell, so a name outside it would go missing in the built app."""
    assert all(n.startswith("splicewell.") for n in BUILTIN)
    assert all(p.module.startswith("splicewell.") for p in PANELS.values())
    for name in BUILTIN:
        assert importlib.util.find_spec(name), name


def test_folders_with_code_are_packages():
    """PyInstaller skips a folder that has no __init__.py."""
    src = ROOT / "src" / "splicewell"
    missing = {str(p.parent.relative_to(src)) for p in src.rglob("*.py") if not (p.parent / "__init__.py").exists()}
    assert not missing


def test_licence_texts_are_gathered(tmp_path):
    sys.path.insert(0, str(ROOT / "packaging"))
    try:
        import collect_licenses
    finally:
        sys.path.pop(0)
    lines = "\n".join(collect_licenses.collect(tmp_path / "licenses"))
    for name in ("python ", "pyside6-essentials", "shiboken6", "av ", "numpy", "scipy", "wgpu", "sounddevice", "pyinstaller"):
        assert name in lines
    assert "see its files (text in texts/)" not in lines, "a package with no licence named and no file"
    for name in ("GPL-3", "LGPL-3", "LGPL-2.1", "GPL-2", "Apache-2.0"):
        assert (tmp_path / "licenses" / "texts" / f"{name}.txt").stat().st_size > 5000


@pytest.mark.slow
@pytest.mark.e2e
def test_self_test_passes_from_source(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "QT_QPA_PLATFORM": "offscreen"}
    report = tmp_path / "report.txt"
    r = subprocess.run([sys.executable, "-m", "splicewell", "--self-test", str(report)], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Result: all good" in report.read_text(encoding="utf-8")
