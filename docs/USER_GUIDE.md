# Using Splicewell

Short answers to "how do I...?", in the order most edits go. Commands are written with their menu first, like **File > Save**. Their
keys are in [SHORTCUTS.md](SHORTCUTS.md). On a Mac, press Command for Ctrl and Option for Alt.

Can't find something? Press **Ctrl+K** and type what you want to do. It searches every command and runs the one you pick.

* [The window](#the-window)
* [Start a project](#start-a-project)
* [Bring in clips](#bring-in-clips)
* [Cut](#cut)
* [Titles, effects and transitions](#titles-effects-and-transitions)
* [Move, size and animate](#move-size-and-animate)
* [Change speed](#change-speed)
* [Colour](#colour)
* [Sound](#sound)
* [Subtitles](#subtitles)
* [Export](#export)
* [When something is slow or wrong](#when-something-is-slow-or-wrong)

## The window

Four pages at the top follow the order of the work. **Edit** is for cutting, **Grade** for colour, **Sound** for the mix and
**Export** for finished files. They all show the same timeline, so you can go back and forth as you like.

On the Edit page your clips are in the **Library** at the top left, the picture is in the middle, the
settings of whatever you have selected are in the **Inspector** on the right, and the timeline runs along the bottom.
Drag the gaps between panels to resize them. **View > Reset layout of this page** puts them back.

![The Edit page](images/edit.png)

## Start a project

**File > New project** asks for the frame size and rate. If you are not sure, use the size and rate of most
of your footage. You can change the size later with **Timeline > Timeline settings**.

Save with **File > Save**. Every save keeps the one before it, and **File > Earlier versions** brings one back. In between, Splicewell puts a safety
copy of unsaved work aside a few seconds after each change. If the app or the computer stops suddenly, it offers you that copy at the next start.

A project file does not contain your clips. It remembers where they are. To move a project to another computer or put it
away, use **File > Collect project and media**, which copies everything into one folder.

## Bring in clips

Drag files or whole folders into the Library, or use **File > Import media**. Your files are never changed or
moved. Folders become bins, and numbered pictures become one clip.

* Move the mouse across a clip's picture to skim through it.
* Double-click a clip to look at it on its own in the **Source** tab. Mark the part you want with **I** and **O**.
* Then drag it to the timeline, or press **F9** to insert it at the playhead, **F10** to put it over what is there, or **F12** to add
  it at the end.
* The search box finds clips by name. The filter button next to it finds them by kind, rating or colour, and shows clips you have not used yet.

If a clip shows as missing because it was moved or renamed, use **File > Find missing media** and point at the
new folder. Splicewell looks for all missing clips there at once.

## Cut

Clips sit on tracks. Picture tracks are stacked, and the one on top covers those below. Sound tracks are added together.
A clip's picture and its sound are linked and move as a pair. Turn that off for a moment by
holding Alt while you click one, or for good with **Clip > Unlink**.

| To do this | Do that |
| --- | --- |
| Cut at the playhead | **Clip > Split at playhead** (Ctrl+B) |
| Shorten or lengthen a clip | Drag its edge |
| Shorten it to the playhead and close the gap | **Q** for the start, **W** for the end |
| Remove a clip and close the gap | Select it and press **Delete** |
| Join two halves you cut by mistake | Select one and press **Ctrl+J** |
| Remove a clip and leave a gap | Select it and press **Backspace** (the key marked delete on a Mac) |
| Move a clip | Drag it. Hold Ctrl to push the others aside instead of covering them |
| Copy a clip | Hold Alt and drag it |
| Remove a stretch of time | Mark it with **I** and **O**, then **Mark > Extract range, close the gap** |
| Show another part of a clip without moving it | Slip tool (**Y**), then drag inside the clip |

Deleting a title or a cutaway that lies over another shot never takes anything out of that shot, so its space stays open.

Music that you drop together with clips goes on a sound track of its own under them.

To treat several clips as one, select them and use **Clip > New compound clip**. Double-click it to work on what is inside, and use the
arrow beside the timeline's name to come back out.

**F** opens the picture at the playhead in the Source tab, at the same frame.

Clips snap to each other, to the playhead and to markers. **N** turns that off and on, and holding Shift while you drag does the
opposite for a moment. Every step can be undone with **Ctrl+Z**, up to 500 steps back.

Play with **Space**. **J**, **K** and **L** play backwards, stop and play forwards, and go faster each time you press. The arrow keys
step one frame, and up and down jump from cut to cut. Press **M** to leave a marker.

## Titles, effects and transitions

They are all in the **Effects** tab next to the Library. Move the mouse over one to see what it does.

* Drag a **title** or a **generator** to an empty picture track above your clip. Or press **Ctrl+Shift+T** to
  put a title at the playhead and start typing. Set its look in the Inspector. Double-click a title to change its words.
* Drag an **effect** onto a clip, or select the clip and double-click the effect. It appears in the Inspector under **Effects**, where you
  can change its settings, switch it off, move it up or down, or remove it. Effects work from top to bottom.
* Drag a **transition** onto a cut, or put the playhead there and press **Ctrl+T** for a cross dissolve. A transition needs some
  unused footage on both sides of the cut. If there is none, shorten the clips a little first.

To put one effect over several clips, use **Timeline > Add adjustment clip** and add the effect to that.
To use the same settings on other clips, select it, use **Clip > Copy attributes**, select the others and use **Clip > Paste attributes**.

## Move, size and animate

Select a clip and drag the handles on the picture to move, scale or turn it. The buttons at the top left of the viewer
switch to cropping. Exact numbers are in the Inspector under **Transform** and **Crop**.

To animate a setting, press the small diamond beside it. That puts a keyframe at the playhead. Move the playhead, change the value, and a second keyframe is
made for you. Splicewell fills in everything between. **Clip > Go to the next keyframe** and its partner jump between them.

## Change speed

**Clip > Speed** changes how fast a clip plays, by percentage or by the length you want, and can run it backwards. Voices keep their pitch.
In the Inspector you can add a ramp, so that the speed changes during the clip. **Clip > Freeze frame** holds the picture at the
playhead. For smoother slow motion, try the other choices under **Smoothing** in the Inspector.

## Colour

![The Grade page](images/grade.png)

Open **Grade** and select a clip on the timeline or put the playhead on it. A good order to work in:

1. **Exposure and contrast.** Watch the scopes on the right while you turn **Contrast** or drag the rings under the wheels. Lift
   moves the dark parts, Gamma the middle and Gain the bright parts.
2. **Balance.** Use **Warmth** and **Tint**, or drag inside a wheel towards the colour you want more of.
   The wand button above the wheels balances a shot for you, or matches it to the shot before, the shot after or one you keep as the reference.
3. **Strength of colour.** Use **Saturation**, gently.
4. **A look.** Pick one on the left and press **Apply**. LUT files (`.cube`) go in with the cube button.

To change only part of the picture, press **Alt+S** to add a node. A node is one step of the grade, and steps run from left to right. Then limit that node with
a shape or a range of colours, using the buttons above the curves. Press **Track** under a shape to make it
follow what it covers.

**View > Before and after wipe** compares the grade with the original. Copy a grade with **Grade > Copy grade** and paste it on
another clip. Save one you like with **Grade > Save this look**.
For other programs, **Grade > Export grade as a LUT** writes a `.cube` file. A grade that you turn off stays off in exports, and the Export page says so.

## Sound

![The Sound page](images/sound.png)

Drag the line across a sound clip up or down for its volume, and drag its top corners inwards for fades. On the Sound page every track has a
strip in the **Mixer** with volume, left and right, mute, solo and room for effects such as an equaliser or a compressor.

* **Voice over music:** choose the music clips and use **Sound > Duck music under speech**.
* **Clips at different volumes:** select them and use **Sound > Normalise clips**.
* **Clicks at cuts:** **Sound > Crossfade the cuts of selected clips**.
* **Record your voice:** **Sound > Record voice**. The first time, your computer asks whether Splicewell may use the microphone.
* **Noisy recording:** add **Noise reduction** and let it learn from a second where nobody speaks.

The **Loudness** tab measures the whole timeline and can match it to what a site or a broadcaster asks for. -14 LUFS suits
most video sites, -16 podcasts and -23 European television.

## Subtitles

**Timeline > Add subtitle track**, then **Timeline > Add subtitle at playhead** and type. Drag the edges to set when each one shows. When you export you can
draw them into the picture, put them in the file so that viewers can switch them on, or write them as a separate `.srt` or `.vtt` file.

## Export

![The Export page](images/export.png)

1. Open **Export** and choose a preset. **Online video 1080p** is right for most things.
2. Choose where the file goes.
3. Check the size and the estimate below, then press **Export now**. **Add to queue** collects several exports to run one after the other.

You can go on editing while it runs. The export uses the project as it was when you pressed the button.
To export a part, mark it with **I** and **O** and set **Range** to match. **File > Quick export** repeats your last settings
without leaving the page you are on.

To hand the cut to another editor, use **File > Export timeline for another editor**. It writes EDL, FCPXML or OpenTimelineIO.
Cuts, positions and speeds travel. Effects and grades do not.

When your graphics card has an encoder that works, Splicewell can use it, which is much faster. The encoders that run on the
processor give a slightly better picture at the same file size.

Splicewell can also export without its window, which is handy for a script or a server:

```
splicewell render film.splicewell -o film.mp4 --preset online-1080
```

## When something is slow or wrong

* **Playback stutters.** Set the picture quality above the viewer to a half or a quarter. It only changes what you see while
  editing, never the export. For heavy footage, right-click the clips in the Library and make proxies, which are small stand-in copies. The export still
  uses the originals.
* **No sound.** Look at the mute and solo buttons on the tracks, then at the sound device under **Edit > Settings**.
* **A setting seems to do nothing.** Look whether the clip, the effect or the node is switched off, and whether another clip above covers it.
* **It crashed.** Start it again and take the recovered project. **Help > Show the log** opens the folder with the details. If you
  report the problem, **Help > Copy diagnostic info** gives you text to paste. Read it first. Nothing is ever sent by itself.
* **Does it work on this computer at all?** Run it with `--self-test` from a terminal for a short report.
