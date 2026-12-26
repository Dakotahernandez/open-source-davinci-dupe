# Trading timelines with other programs

File, Import timeline and Export timeline for another editor. The format follows the file name.
The code is in `src/splicewell/projectio/interchange/`, one module for each format, all giving an
`Imported` (timelines, media, warnings) that `merge` adds to a project.

| | OpenTimelineIO `.otio` | FCPXML 1.9 `.fcpxml` | CMX3600 EDL `.edl` |
| --- | --- | --- | --- |
| Tracks | all | all | one video, up to four sound |
| Cuts and gaps | yes | yes | yes |
| Transitions | yes | as cross dissolves | as dissolves |
| Constant and reverse speed | yes | yes | yes |
| Speed ramps | kept for Splicewell, average elsewhere | average | average |
| Volume, pan, fades | kept for Splicewell | yes, first value of keyframes | picture fades |
| Position, scale, rotation, crop, opacity | kept for Splicewell | yes, first value of keyframes | no |
| Titles | kept for Splicewell | plain text, size, colour | as placeholders |
| Effects and grades | kept for Splicewell | no | no |
| Markers | yes | yes | names and colours |
| Compound clips | nested | opened up on export, read on import | opened up |

Every export says in the window what it had to leave out.

## Good to know

* An EDL does not name its frame rate. Splicewell writes it in a comment line and reads it back from
  there. For lists from elsewhere it uses the open timeline's rate when the timecode fits.
* EDLs give source timecode, so import the camera files first. A list read without them shows its
  clips offline.
* Media is matched by full path, then by a file name that only one item in the project has.
* These files are written to the public descriptions of the formats and tested by reading them back.
  They have not been opened in every editor there is.
* Subtitles travel as `.srt` or `.vtt`, and markers as `.csv` or as chapter lines for a video page.
