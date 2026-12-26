import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import decode_file, project_with, read_number
from splicewell import cli
from splicewell.projectio.store import save


@pytest.fixture
def film(clips, tmp_path):
    p, _ = project_with([clips["a"]], frames=24, width=320, height=180)
    return save(p, tmp_path / "film.splicewell")


def test_render_by_ending_range_and_size(film, tmp_path, capsys):
    out = tmp_path / "o.mkv"
    assert cli.main(["render", str(film), "-o", str(out), "--start", "6", "--end", "0:18", "--size", "160x90", "--quality", "good", "--software"]) == 0
    frames, sound, _ = decode_file(out)
    assert [read_number(f) for f in frames] == list(range(6, 18)) and frames[0].shape == (90, 160, 3) and len(sound)
    assert str(out) in capsys.readouterr().out
    assert cli.main(["render", str(film), "-o", str(out)]) == 2
    assert "already there" in capsys.readouterr().err


def test_render_with_a_preset(film, tmp_path, capsys):
    assert cli.main(["render", str(film), "-o", str(tmp_path / "x.mov"), "--preset", "master-prores", "-q"]) == 0
    assert len(decode_file(tmp_path / "x.mov")[0]) == 24
    assert cli.main(["render", str(film), "-o", str(tmp_path / "still.png"), "--preset", "still", "--start", "5", "-q"]) == 0
    assert read_number(decode_file(tmp_path / "still.png")[0][0]) == 5


def test_errors_are_plain(film, tmp_path, capsys):
    for args, text in ((["-o", "x.xyz"], "does not say what to write"), (["-o", "x.mp4", "-p", "nope"], "No preset"), (["-o", "x.mp4", "--size", "big"], "not a size"),
                       (["-o", "x.mov", "-p", "gif"], "writes .gif files")):
        assert cli.main(["render", str(film), *args]) == 1
        assert text in capsys.readouterr().err
    assert cli.main(["render", str(film), "-o", "x.mp4", "-t", "Nope"]) == 2
    assert cli.main(["render", str(tmp_path / "none.splicewell"), "-o", "x.mp4"]) == 1


def test_lists(capsys):
    assert cli.main(["presets"]) == 0 and "online-1080" in capsys.readouterr().out
    assert cli.main(["encoders"]) == 0 and "libx264" in capsys.readouterr().out


@pytest.mark.slow
def test_works_as_a_program_with_no_display(film, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    r = subprocess.run([sys.executable, "-m", "splicewell", "render", str(film), "-o", str(tmp_path / "o.mp4")], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert len(decode_file(tmp_path / "o.mp4")[0]) == 24
