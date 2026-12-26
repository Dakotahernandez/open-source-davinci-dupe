import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SPLICEWELL_CACHE", tempfile.mkdtemp(prefix="splicewell-test-"))
os.environ["SPLICEWELL_HOME"] = tempfile.mkdtemp(prefix="splicewell-test-")  # never the person's own settings
sys.path.insert(0, str(Path(__file__).parent))

import pytest  # noqa: E402

from helpers import make_clip  # noqa: E402


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    """Two generated clips: 'a' is numbered from 0, 'b' from 1000. 2 s each, 24 fps, 320x180."""
    d = tmp_path_factory.mktemp("media")
    return {"a": make_clip(d / "a.mp4"), "b": make_clip(d / "b.mp4", offset=1000, beep_hz=440)}
