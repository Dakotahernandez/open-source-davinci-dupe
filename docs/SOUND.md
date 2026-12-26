# Sound in Splicewell

Samples are float32 stereo at the timeline's rate. Nothing is clipped until it is played or written.
`audio.mixer.Mixer.render(project, timeline_id, start, count)` is the only way sound is made, for
playback, export and analysis alike.

## Order

Source, channel choice, speed, clip effects, clip level, fades and pan. Then the track's effects, level
and pan. Then the sum, the master effects and the master level. A solo on any track mutes the others.

## Exact places

* Sample 0 of a file is its first picture, or its first sound when it has no picture. Start offsets, edit
  lists and encoder priming come from the timestamps. Files that keep times in whole milliseconds are put
  back on the grid of their frame size. `tests/test_audio_mixer.py` and `tests/test_audio_source.py` check
  mp4, mov, mkv, m4a, wav and mp3 against the sound that went in, from the top and after a seek.
* Files are decoded in pieces of 65536 samples and kept in a cache of 384 MB. The piece after the one in
  use is decoded ahead in a thread.
* Rate changes use a polyphase filter whose output sample `m` is the source at exactly `m / rate` seconds,
  so a request gives the same samples wherever it starts.
* Hard cuts get a fade of half a millisecond on each side, inside the clip. A take that was split and not
  moved plays on untouched.

## Effects that remember

Sound is made in blocks of 2048 samples on a fixed grid, and a request is cut from them, so its size never
changes the result. Effects with memory run forward without a break while requests follow each other. After
a jump they are reset and fed the sound before the new place: as long as the slowest effect in the chain
asks for (`Processor.settle`), up to 1 second for playback and 2 seconds for export, and never from before
the first clip. An effect with `latency` is fed that much early, so the sound stays in step.

`Processor.process` must give the same samples however the sound is cut up. Loops over samples are too slow
in Python. Attack and release use `dsp.Follower`, where the release is a running maximum in the log domain
and the attack an ordinary one-pole filter.

An edit during playback goes on from the running state. Levels slide to their new value over one block, and
moved or cut clips are crossfaded over it.

## Speed

With the pitch kept, sound is made of 48 ms pieces that overlap by half and are lined up to continue each
other. Very steady tones can waver a little once in about 25 seconds, where chains of pieces are joined.
With the pitch following, it is read through a windowed sinc filter that narrows as the speed goes up. Held
frames are silent.

## Loudness

`audio.loudness` follows ITU-R BS.1770-4 with the gates of EBU R 128, and the loudness range of EBU Tech
3342. True peak is measured at four times the rate. The tests use the signals of EBU Tech 3341 and 3342.

## Limits

* The first sound stream of a file is used.
* Surround files are folded down to stereo, and the mix is stereo.
* A clip's own effects stop at the clip's end. Put a reverb on the track to let it ring out.
* MP3 in AVI plays 25 ms late, since AVI has no place to say how much the encoder added.
