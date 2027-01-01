# Splicewell

Splicewell is a free desktop video editor for Windows, Mac and Linux. You bring in clips, cut them on a timeline with
several tracks, add titles and effects, adjust the colours, mix the sound and export a finished file.
It runs on your own computer. There is no account, and nothing you edit leaves the machine.

![The edit page with the demo project open](docs/images/edit.png)

![The grade page, with wheels, curves, nodes and scopes](docs/images/grade.png)

It is young. A lot works and is tested, some of it has never met real camera footage or a real graphics card, and
there are gaps. [docs/STATUS.md](docs/STATUS.md) says honestly which is which. Keep copies of your footage, and try it on something small first.

## Get it running

### From the source

This is the surest way today. You need [Python](https://www.python.org/downloads/) 3.12 or newer. On Windows, tick
"Add python.exe to PATH" in its installer. Then download this repository (the green **Code** button, then **Download ZIP**, and unpack it) or
clone it, open a terminal in its folder and run one line.

On Windows:

```
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

On a Mac or Linux:

```
sh scripts/run.sh
```

The first start downloads what the editor needs (about 400 MB on disk) into a folder called `.venv` inside this one, and later starts are
quick. To remove everything, delete the folder. If you would rather do it by hand:

```
python -m venv .venv
.venv\Scripts\activate          (on a Mac or Linux: . .venv/bin/activate)
python -m pip install -e .
python -m splicewell
```

On Linux you may also need a few system libraries. On Ubuntu that is `sudo apt install libportaudio2 libxcb-cursor0`.

### As a packaged app

There is no published release yet. The automatic builds make an app for each system, and you can download them while signed in to
GitHub. Open **Actions**, choose **Build the apps**, pick the newest run with a green tick, and scroll down to **Artifacts**.

* **Windows** 10 (1809) or newer, 64-bit. Download the file that ends in `-windows-x64-setup.exe` and open it. It needs no administrator.
  (`Splicewell-windows-x64` holds the same installer and a zip that runs from any folder.) When "Windows protected your PC" appears, choose **More info** and then **Run anyway**.
* **Mac** with Apple silicon, macOS 13 or newer. Open the `.dmg` and drag Splicewell to Applications. The first time, macOS says it could not check the
  app. Choose **Done**, open **System Settings**, then **Privacy & Security**, and choose **Open Anyway**.
* **Linux**, 64-bit, with glibc 2.35 or newer (Ubuntu 22.04 or later). Unpack the archive and run `Splicewell`.

The warnings appear because these builds are not signed with a paid developer certificate. If that makes you uneasy,
run from the source.

## Your first five minutes

No footage at hand? This draws four short clips and some music, and puts them in a finished little edit. It takes a minute or two.

```
.venv/bin/python scripts/make_sample_project.py demo
sh scripts/run.sh demo/demo.splicewell
```

On Windows:

```
.venv\Scripts\python scripts\make_sample_project.py demo
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 demo\demo.splicewell
```

With your own clips:

1. Drag them from your file manager into the **Library**.
2. Drag them onto the timeline, one after the other.
3. Put the playhead where you want to cut and press **Ctrl+B** (Command+B on a Mac).
4. Press **Space** to play and stop.
5. Open the **Export** page, choose where the file goes, and start.

The [user guide](docs/USER_GUIDE.md) goes through it task by task, and there is a [list of shortcuts](docs/SHORTCUTS.md).

## What your computer needs

* 8 GB of memory, and 16 GB or more for 4K.
* A graphics card or built-in graphics that speaks Direct3D 12, Metal or Vulkan. Nearly everything since about 2016
  does. Without one Splicewell still works, drawing on the processor, but much more slowly.
* Room on the disk for your exports.

To find out how a computer does, run it with `--self-test`. It opens the editor without showing it, draws and exports
one second of video, and prints which graphics card and encoders it found.

## More about it

* [User guide](docs/USER_GUIDE.md) and [shortcuts](docs/SHORTCUTS.md)
* [What works and what does not](docs/STATUS.md)
* [How it is built](docs/ARCHITECTURE.md), [how colour works](docs/COLOR.md), [how sound works](docs/SOUND.md) and [how to work on it](docs/CONTRIBUTING.md)
* [Other people's software inside it, and licences](docs/THIRD_PARTY.md)

No licence has been chosen for Splicewell's own code yet. Until one is, you are welcome to read and try it, but you do not have
permission to copy it into other projects or pass it on. The licence page above explains the options.

## The older tools in this repository

The Python files in the top folder came before the editor and still work by themselves. They make test and background videos
(gradients, starfields, a bouncing ball, swirling colours) and enlarge videos and pictures. Start `python media_suite.py` to
choose one from a window. They need NumPy, Tkinter (part of most Python installs) and `ffmpeg` on your PATH.
The editor does not use them.

---

Splicewell is an independent project. It is not affiliated with, endorsed by or connected to Blackmagic Design or
DaVinci Resolve. Those names belong to their owner, and this repository's address mentions one only as a nod to where the idea began.
