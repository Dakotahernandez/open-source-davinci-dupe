# Working on Splicewell

Thank you for looking at the code. This page gets you from a fresh copy to a tested change.

## Setting up

You need Python 3.11 or newer (3.13 is what the packaged apps use) and nothing else. There is no separate FFmpeg to install.

```
git clone https://github.com/Dakotahernandez/open-source-davinci-dupe
cd open-source-davinci-dupe
python -m venv .venv
. .venv/bin/activate            # on Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python scripts/make_sample_project.py demo
python -m splicewell demo/demo.splicewell
```

On Linux you may need a few system libraries. On Ubuntu they are
`sudo apt install libportaudio2 libxcb-cursor0 mesa-vulkan-drivers`.

## Finding your way

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the parts fit together and the nine rules they follow. In short:

* `model/` holds the project as data that never changes in place. Edits are functions that return a new timeline.
* `engine/plan.py` turns a project and a frame number into a plain list of what to draw. `engine/cpu.py` draws it
  with NumPy and `engine/gpu/` draws it on the graphics card. Preview and export use the same plan.
* `effects/` has every picture effect, transition, generator and title.
* `ui/` has one folder for each panel. Panels talk to the session, never to each other.

## Tests

```
ruff check src tests packaging scripts
python -m pytest -n 4 -m "not slow"     # what you run while working
python -m pytest -m slow                # full exports and the self-test
python -m splicewell --self-test        # does the app work on this computer?
```

The tests draw their own clips, so there is no sample media in the repository, and please do not add any. Window tests
run without a screen. Tests marked `gpu` are skipped on a computer with no usable graphics driver.
The automatic checks run all of this on Linux, Windows and macOS for every push, and keep pictures of
each page of the window that you can download from the run.

A good test measures. For example, test frames carry their own number as black and white blocks, so a test can read back which
frame an export really contains.

## Adding an effect, step by step

An effect is a NumPy function, a list of its settings and, if you like, a short shader that does the same on the
graphics card. It then appears in the effects list, the inspector, keyframes, saved projects and exports by itself.

Here is a complete one that fades the picture towards a colour. Put it in a new file, `src/splicewell/effects/wash.py`:

```python
"""A wash of colour over the picture."""

from __future__ import annotations

import numpy as np

from .registry import EffectDef, GpuEffect, GpuPass, ParamDef, register


def _wash(img, p, ctx):
    out = img.copy()                                    # never write into the picture you were given
    colour = np.asarray(p["colour"][:3], np.float32)
    out[..., :3] += (colour - out[..., :3]) * p["amount"]
    return out                                          # no clipping, later effects may want the range


register(EffectDef(
    "stylize.wash", "Colour wash", "stylize",
    (
        ParamDef("colour", "Colour", "color", (0.9, 0.6, 0.3, 1.0)),
        ParamDef("amount", "Amount", "float", 0.25, 0.0, 1.0, 0.01),
    ),
    cpu=_wash,
    gpu=GpuEffect((GpuPass("""
fn effect(uv: vec2f, px: vec2i) -> vec4f {
  let c = load(px);
  return vec4f(mix(c.rgb, p.colour.rgb, p.amount), c.a);
}"""),)),
    description="Tints the whole picture with one colour",
    identity=lambda p: p["amount"] == 0,
))
```

Then:

1. Add `"splicewell.effects.wash"` to `BUILTIN` in `src/splicewell/effects/__init__.py`.
2. Give it a test. `tests/parity.py` has a helper that runs both versions on the same picture and compares them.
3. Run the app and look at it at half and full preview size. Sizes in pixels must be multiplied by `ctx.scale`, or the preview
   will not look like the export.

The id (`stylize.wash`) is written into project files, so it can never change once people use it. The full agreement,
with the rules for transitions, titles, mattes and sound effects, is at the top of `effects/registry.py`.

## Adding a command

Commands are added with `services.actions.add(...)` in a panel's `create` function. That one line gives the command a menu entry,
a keyboard shortcut that people can change, and a place in the shortcut list. After adding one, run
`python scripts/make_shortcuts.py`.

## Building the packaged app

```
python -m PyInstaller packaging/splicewell.spec --noconfirm
dist/Splicewell/Splicewell --self-test
```

The finished app is in `dist/`. On Windows, `packaging/windows/splicewell.iss` makes the installer with Inno Setup. On
a Mac, `packaging/macos/make_dmg.sh 0.1.0` makes the disk image. The "Build the apps" workflow does the same for all three systems and
keeps the results with the run. It does not publish them.

Effects and panels are loaded by name. The spec packs every module under `splicewell`, so a new one is found as long as its
folder has an `__init__.py`.

## Before you send a change

* Keep it to one thing, with a sentence that says what is different for the person using the app.
* No control that does nothing. If a part is missing, leave it out of the window and write it in [STATUS.md](STATUS.md).
* Words in the window are plain and in sentence case. Colours come from `ui/theme.py`, icons from `ui/icons.py`.
* Only your own work. Do not copy code, icons, artwork or text from other editors.
* If you add a dependency, add it to [THIRD_PARTY.md](THIRD_PARTY.md) with its licence. It has to work with the GPL,
  version 3, because of the encoders in the packaged app.
