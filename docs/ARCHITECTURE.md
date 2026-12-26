# How Splicewell fits together

Splicewell is Python 3.11+ with PySide6 for the window, PyAV (FFmpeg) for media, NumPy for the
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

## Tests

`pytest` runs everything with generated clips whose frames carry their number and whose sound beeps at
known times, so frame accuracy and sync are measured, not judged by eye. UI tests run offscreen with
pytest-qt. Mark long ones `slow`, GPU ones `gpu` and full runs `e2e`.
