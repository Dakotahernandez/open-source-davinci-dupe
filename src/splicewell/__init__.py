"""Splicewell, a desktop video editor."""

import os as _os

# Matrix products here are small and run in many threads at once. A maths library with threads of its own
# makes them fight for the cores, and one block of sound could then take fifty times as long. Read when numpy loads.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_name, "1")

__version__ = "0.1.0"
APP_NAME = "Splicewell"
PROJECT_SUFFIX = ".splicewell"
