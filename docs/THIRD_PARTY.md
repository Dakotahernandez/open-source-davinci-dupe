# Other people's software in Splicewell

Splicewell stands on a lot of free software. This page lists every part that the app needs to run, its
licence, where its source is, and what that means when somebody passes on a packaged copy.
The full texts are in the `licenses` folder of the packaged app, and in `packaging/licenses` here.
`packaging/collect_licenses.py` gathers them again at every build, so the folder matches what was packed.

This was checked against the installed packages in December 2026 (PyAV 19.1.0, PySide6 6.12.1, NumPy 2.5.5,
SciPy 1.18.1, wgpu 0.33.0, sounddevice 0.5.6). It is a careful reading by developers, not legal advice.

## Splicewell's own licence has not been chosen

There is no licence file in this repository yet. Until there is one, the code can be read here but nobody else has
been given permission to copy, change or pass it on. Choosing is up to the owner of the repository. What fits:

* **GPL-3.0-or-later** is the simplest match. The packaged app contains x264 and x265, which are under the GPL,
  so the app as a whole has to follow the GPL anyway. One licence then covers the code and the app.
* **A permissive licence such as MIT, BSD or Apache-2.0** works for the source code in this repository. The
  packaged app would still follow the GPL as a whole, because of x264 and x265. People could reuse the
  source on easier terms, but not the app with those encoders inside.
* **A closed or paid-only licence** does not fit the packaged app as it is built today. It would need a
  build of FFmpeg without x264 and x265, and care with every other part below.

Whichever is chosen, whoever passes on the packaged app under the GPL must also offer the exact source it was built
from. A public repository with a tag for each version does that for Splicewell's own code, and the links below
lead to the rest.

## Parts the app uses directly

| Part | Licence | Source | What it means in a packaged copy |
| --- | --- | --- | --- |
| Python 3 | PSF-2.0 | [python/cpython](https://github.com/python/cpython) | Free to include. Keep its notice. |
| PySide6 Essentials, Shiboken6 and Qt 6 | LGPL-3.0-only, or GPL-2.0-only, or GPL-3.0-only | [Qt for Python](https://code.qt.io/cgit/pyside/pyside-setup.git/) and [Qt](https://code.qt.io/cgit/qt/) | Used under the LGPL. See "Swapping Qt" below. |
| PyAV | BSD-3-Clause | [PyAV-Org/PyAV](https://github.com/PyAV-Org/PyAV) | Free to include. Keep its notice. The FFmpeg libraries inside it have their own terms, listed below. |
| NumPy | BSD-3-Clause, with parts under 0BSD, MIT, Zlib and CC0-1.0 | [numpy/numpy](https://github.com/numpy/numpy) | Free to include. Keep its notices. |
| SciPy | BSD-3-Clause | [scipy/scipy](https://github.com/scipy/scipy) | Free to include. Keep its notices. |
| wgpu-py | BSD-2-Clause | [pygfx/wgpu-py](https://github.com/pygfx/wgpu-py) | Free to include. Keep its notice. |
| wgpu-native | MIT or Apache-2.0 | [gfx-rs/wgpu-native](https://github.com/gfx-rs/wgpu-native) | Free to include. It contains Rust libraries, mostly under the same two licences. |
| rendercanvas | BSD-2-Clause | [pygfx/rendercanvas](https://github.com/pygfx/rendercanvas) | Comes with wgpu-py. |
| sounddevice | MIT | [spatialaudio/python-sounddevice](https://github.com/spatialaudio/python-sounddevice) | Free to include. Keep its notice. |
| PortAudio | MIT | [PortAudio/portaudio](https://github.com/PortAudio/portaudio) | The library that sounddevice speaks to. |
| CFFI and pycparser | MIT-0 and BSD-3-Clause | [python-cffi/cffi](https://github.com/python-cffi/cffi), [eliben/pycparser](https://github.com/eliben/pycparser) | Used by wgpu-py and sounddevice. |
| PyInstaller's start program | GPL-2.0-or-later with an exception | [pyinstaller/pyinstaller](https://github.com/pyinstaller/pyinstaller) | The exception lets it start a program under any licence. PyInstaller itself is not in the app. |

NumPy and SciPy each bring OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI) and, depending on the system, the
GCC runtime libraries libgfortran (GPL-3.0-or-later with the GCC runtime exception, which allows any use) and
libquadmath (LGPL-2.1-or-later).

## FFmpeg and what is inside PyAV

PyAV's packages carry FFmpeg 9.1 and the encoders and decoders it was built with. We asked the library
itself (`splicewell --self-test` prints the same answer). It reports "LGPL version 3 or later", and its build
options include `--enable-version3`, `--enable-libx264` and `--enable-libx265`.

Those two are the important ones. x264 and x265 are under the GPL, version 2 or later. FFmpeg's own report of its
licence does not change that. A program that is passed on together with them has to follow the GPL as a
whole, and together with FFmpeg's LGPL version 3 that comes to **GPL version 3 or later**. We treat the packaged app that way.

| Inside PyAV | Licence | What it does |
| --- | --- | --- |
| [FFmpeg](https://ffmpeg.org) | LGPL-3.0-or-later as built | Reads and writes files, and most formats |
| [x264](https://www.videolan.org/developers/x264.html) | GPL-2.0-or-later | Writes H.264 |
| [x265](https://bitbucket.org/multicoreware/x265_git) | GPL-2.0-or-later | Writes H.265 |
| [SVT-AV1](https://gitlab.com/AOMediaCodec/SVT-AV1) | BSD-3-Clause-Clear, with a patent licence from the Alliance for Open Media | Writes AV1 |
| [libvpx](https://chromium.googlesource.com/webm/libvpx) | BSD-3-Clause | Writes VP8 and VP9 |
| [dav1d](https://code.videolan.org/videolan/dav1d) | BSD-2-Clause | Reads AV1 |
| [Opus](https://opus-codec.org) | BSD-3-Clause | Opus sound |
| [LAME](https://lame.sourceforge.io) | LGPL-2.0-or-later | Writes MP3 |
| [libwebp](https://chromium.googlesource.com/webm/libwebp) | BSD-3-Clause | WebP pictures |
| [libass](https://github.com/libass/libass), [FreeType](https://freetype.org), [HarfBuzz](https://github.com/harfbuzz/harfbuzz), [FriBidi](https://github.com/fribidi/fribidi), [libunibreak](https://github.com/adah1972/libunibreak) | ISC, FreeType licence or GPL-2.0, MIT, LGPL-2.1-or-later, Zlib | Subtitles in FFmpeg's filters |
| [libvmaf](https://github.com/Netflix/vmaf) | BSD-2-Clause-Patent | Picture quality measurement, not used by Splicewell |
| [Intel VPL](https://github.com/intel/libvpl), and the interfaces to NVENC, NVDEC and AMF | MIT | Encoders on Intel, NVIDIA and AMD graphics cards. The drivers are not included |
| zlib | Zlib | Compression |
| Linux only: [GnuTLS](https://www.gnutls.org), Nettle, GMP, libtasn1, libunistring | LGPL-2.1-or-later, or LGPL-3.0-or-later or GPL-2.0-or-later | Secure connections, not used by Splicewell |
| Linux only: ALSA, libdrm, XCB and Xau | LGPL-2.1-or-later for ALSA, MIT for the others | Devices and the screen |

On a Mac the Apple encoders (VideoToolbox and AudioToolbox) are part of macOS. On Windows, Media Foundation is part of Windows.
Neither is packed with the app.

## Swapping Qt

The LGPL gives everyone who gets the packaged app the right to use it with their own changed copy of Qt and
PySide6. The app is packed as a folder of ordinary files for this reason, never as one sealed file:

* Windows and Linux: Qt's libraries are in `_internal/PySide6` (on Linux in `_internal/PySide6/Qt/lib`).
* Mac: they are in `Splicewell.app/Contents/Frameworks/PySide6`. After a change, run
  `codesign --force --deep --sign - Splicewell.app`, because macOS refuses an app whose files do not match its signature.

Replace a file with your own build of the same Qt version and start the app. Nothing in Splicewell checks
for or prevents this. You can also run Splicewell from its source with any PySide6 that you install.

The same goes for the other LGPL libraries, which are in `av.libs` (Windows and Linux) or `av/.dylibs` (Mac).
Only the Qt parts that the app needs are packed. The parts of Qt that are offered under the GPL alone, such as
its virtual keyboard and chart modules, are left out.

## Patents on video formats

Licences for code are one thing and patents are another. Companies hold patents on H.264, H.265 and AAC in
some countries, and groups of them ask for fees from those who sell or give out products that write or read these formats.
x264, x265 and FFmpeg give you their code, not those patent rights. For somebody who edits their own videos this has rarely
mattered in practice. For somebody who distributes an app in large numbers, sells it, or builds a business on it, it is a
question for a lawyer. AV1, VP9 and Opus were made to be free of such fees, and Splicewell can export them.
