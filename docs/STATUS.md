# Where things stand

An honest list for version 0.1.0, last looked over on 31 December 2026. "Tested" means that automatic tests measure the result, for
example by reading frame numbers and sound levels back out of an exported file. "Not on real hardware" means
that nobody has yet sat at a computer of that kind and used it for an edit.

## Works, and is tested

* Cutting on several tracks: move, trim, ripple, roll, slip, slide, split, insert, overwrite, extract, markers, linked picture and sound,
  compound clips, and undo for every step.
* Exact frames from common files (H.264, H.265, ProRes, DNxHR, VP9, AV1, still pictures, picture sequences), mixed frame rates in one
  timeline, turned phone videos and HDR sources brought into Rec.709.
* Real recordings from phones and GoPros, among them upright ones, changing frame rates, 10-bit HDR and 4K. In December 2026 about
  250 published sample files were read by a script. None stopped the app, and the ones it cannot read, such as copy-protected files, say why.
* Position, scale, rotation, crop, opacity, blend modes, speed changes and keyframes with curves.
* Titles, generators, picture effects and transitions. Each is drawn both by the processor and on the graphics card, and the
  two are compared.
* Grading with nodes, wheels, curves, LUTs, colour range and shape mattes, and scopes. Shapes can follow what they cover, a shot can be
  balanced or matched to another, and a grade can be saved as a `.cube` LUT or a colour decision list.
* A mixer with effects, fades, keyframes, loudness measuring and normalising. In exported files, sound lands within
  a hundredth of a second of where it belongs.
* Export to MP4, MOV, MKV, MXF, WebM, GIF, WebP, picture sequences and sound files, with a queue, and from a terminal.
* Saving, earlier versions, recovery after a crash (changes are kept within a few seconds), finding moved media, and collecting a project into one folder.
* Reading and writing EDL, FCPXML and OpenTimelineIO for other programs, and SRT and VTT subtitles.

## Works, with limits

* **Large projects.** Tests use generated timelines of up to 2,000 clips and two hours. Nobody has yet cut a long film with it.
* **Playback speed.** Two or three layers of 1080p should play smoothly on ordinary graphics. 4K with many effects will drop
  frames. Lower the viewer's quality or make proxies.
* **HDR and camera colour.** HDR and camera log footage can be read and brought into Rec.709. The timeline itself is Rec.709, and
  there is no HDR export or HDR viewing.
* **Dolby Vision made for streaming.** Files with only a Dolby Vision picture (profile 5) show green and purple colours. Phones
  record an ordinary HDR picture as well, and that is read.
* **Memory.** A long project settles at about 2.5 GB, and an export can take it past 3.5 GB. On a computer with 8 GB, close other large programs first.
* **Without a graphics card.** A 1080p export runs at about 5 to 8 frames a second on a small processor. A few effects, such as strong lens blur and
  noise reduction, can take many seconds for each frame there.
* **Automatic colour.** Auto balance goes too far when one colour fills the picture, such as a close-up of a face.
* **AVI files with MP3 sound.** The sound can be about 25 thousandths of a second late.
* **Interchange.** Cuts, positions, speeds and simple transitions travel. Effects and grades are Splicewell's own and stay behind.
* **Windows and open files.** While a clip is in use, Windows may refuse to rename or delete its file until the project is closed.

## Not there yet

* Plug-ins from other companies (OpenFX, VST, Audio Units) and scripting.
* Exporting HDR, and 5.1 or other surround sound. Everything is mixed to stereo.
* Camera RAW formats.
* Several people working in one project at once.
* Hardware control panels, tape, and output through dedicated video cards.
* Automatic subtitles from speech.
* A choice of languages. The window is in English only.

## Not tried on real hardware

The automatic checks run on rented machines without a screen, a sound card or a normal graphics card. This is what they do and do not show.

| | Checked automatically | Never tried by a person yet |
| --- | --- | --- |
| Windows, 64-bit | Tests, the packaged app, the installer, and drawing through Direct3D 12 in software | A real graphics card, sound coming out of speakers, screens at 125% or 150%, several screens |
| Mac, Apple silicon | Tests, the packaged app, drawing through Metal on a virtual graphics card, Apple's H.264 and H.265 encoders | A real Mac's screen and trackpad, the first-start warning, the microphone question |
| Linux, 64-bit | Tests, the packaged app, drawing through Vulkan in software | A desktop under X11 or Wayland, real graphics drivers |
| Encoders on NVIDIA, Intel and AMD cards | That they are included, and that a card that is not there is noticed and skipped | Any export with them |
| Playback | Timing with a pretend sound card | Hours of real playback, Bluetooth headphones, unplugging a device while playing |

There is no build for Macs with Intel processors or for Windows on ARM. The source may run there.

The packaged apps are not signed, so Windows and macOS warn about them. The [README](../README.md) says what to do.

If you try one of the untested things, a short report helps a great deal, also when it simply works. Run the app with
`--self-test` and include what it prints.
