# How Splicewell fits together

Splicewell is Python 3.12+ with PySide6 for the window, PyAV (FFmpeg) for media, NumPy for the
reference picture and sound code, and wgpu (Metal, Direct3D 12, Vulkan) for speed. Python stays
in charge and never touches a pixel in a loop.

```
model/       immutable project data, keyframes, serialization, pure edit operations
engine/      plan.py: project + frame -> FramePlan. cpu.py: reference renderer. gpu/: wgpu renderer
effects/     every picture effect, transition, generator, title and matte, behind registry.EffectDef
color/       grading maths, LUTs, scopes
media/       probing, decoding, caches, thumbnails, waveforms, proxies
audio/       mixer, sound effects, meters, device output
playback/    the real-time clock and frame prefetch
export/      encoders, presets, render queue
projectio/   save, autosave, recovery, relink, archive, interchange formats
ui/          session.py (the shared state), pages.py (layout), one folder for each panel
```

## Rules every part follows

1. **The model is immutable.** Edits are pure functions `Timeline -> Timeline` or `Project ->
   Project`, run through `session.apply` or `session.edit_timeline`. Undo is free, and render
   threads hold a snapshot with no lock. Never mutate a dict field: copy it and `replace`.
2. **Time.** Timeline positions are int frames. Source positions are `Fraction` seconds. Never use
   floats for either. Convert with `model.source_time` and `audio.mixer.frame_to_sample`.
   Clip keyframes are in frames from the clip's start, so an operation that moves the head of a clip
   must shift them.
3. **Planner, then renderer.** `plan_frame` reads the model and gives plain numbers. Renderers read
   only the plan. Preview and export share both, so what you see is what is written.
4. **Pictures** are float32 RGBA, straight alpha, display-referred Rec.709, `(H, W, 4)`, unclipped.
5. **NumPy is the reference, WGSL must match it.** See `effects/registry.py` for the contract and
   `tests/helpers.py` for the tolerance.
6. **Panels only know the session and the services.** `create(session, services) -> QWidget`.
   No panel imports another. No slow work on the UI thread: use a worker and a signal back.
7. **No fake controls.** A control that does nothing is not shown. What is missing goes in
   `docs/STATUS.md`.
8. **Text in the window** is plain and in sentence case. Errors say what happened and what to do.
   Colours come from `ui/theme.py`. Icons are our own, drawn in `ui/icons.py`.
9. **Original work only.** Similar workflow to other editors is fine. Their names, code, icons,
   artwork and text are not.

## What the shell gives every panel

* `services.actions.add(id, label, fn, shortcut, menu, group, enabled=, visible=, checked=, icon=)` puts a
  command in the menus, the command search and the shortcut editor. `menu` may name a submenu
  ("Clip/Speed"). `enabled` and friends are asked again after edits and selection changes, so keep
  them quick. The first command on a shortcut keeps it, and the log names the second.
* `services.jobs.run(title, work, done=, failed=)` runs `work(job)` on a worker thread. Call
  `job.report(0..1, "detail")` as it goes and `job.check()` where it can stop. `done(result)` runs on
  the UI thread. Work with a thread of its own uses `job = services.jobs.add(title, cancel=fn)`, then
  `job.report`, and `job.finish(result)` or `job.fail(message)`. All of it shows in the status bar with
  progress and a cancel button. An error without a `failed` handler becomes a notice.
* `services.notify(text, level="info"|"warn"|"error", action="", do=None)` shows a note in the corner
  that stops nobody. `session.status.emit(text)` is for passing remarks.
* `services.settings["key"]`, `.set(key, value)` and `.on_change(fn)` hold what belongs to the person, with
  defaults in `config.py`. What belongs to a project goes in `project.settings`.
* `ui/wiring.py` is where a setting reaches the part that obeys it, at start and when it changes.
* `ui/formats.py` has the picture sizes and rates on offer, and `timeline_format(project)` for a new
  timeline that follows the project's settings (`project_setting(project, key)` reads one).
* `ui/dialogs/base.py` has `Dialog` and `Form`, and `ui/dialogs/ask.py` has `ask` and `tell`, so that
  every dialog looks the same.
* `projectio/files.py` knows every file a project uses. An effect parameter of kind "file" is found by
  itself, so collecting and relinking include it.
* `services.documents` opens, saves, autosaves and recovers. Its `recent_changed` and `opened` tell you when.
* Folders come from `config.py` (`data_dir`, `cache_dir`). `SPLICEWELL_HOME` moves them all, as tests do.

## How a frame is drawn

`geometry.py` works out where every layer lands and which can be skipped, for both renderers. For each
layer: decode (at the size it needs, up to 8x for a zoom), effects, grade, then one pass that places it
and blends it. Shrinking averages the source, enlarging and turning use a cubic. An adjustment layer
changes what is below it. A transition gets both sides already placed.

`select.make_renderer` takes the best graphics card, or numpy when there is none. The GPU renderer works
in half floats, records a frame under a lock and reads it back later, so `begin(...)` can keep two or
three frames in flight. An effect without WGSL, or whose shader a driver refuses, runs in numpy at that
step alone. After a failure the frame is drawn in numpy, and the device is opened again. The viewer's
frames are remembered by a hash of their plan in `cache.py`.

`python tools/bench_render.py` measures all this on your computer.

## Tests

`pytest` runs everything with generated clips whose frames carry their number and whose sound beeps at
known times, so frame accuracy and sync are measured, not judged by eye. UI tests run offscreen with
pytest-qt. Mark long ones `slow`, GPU ones `gpu` and full runs `e2e`.
