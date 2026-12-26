# cineAlign — Aligning Film Scans in Colour and Position

![cineAlignQt with real data](images/01-cineAlignQt.png)

*cineAlignQt — the search area on the sprocket hole, and the shift found for every frame of the reel.*

cineAlign brings the frames of a film scan into line in two respects: what their colours are, and where the picture sits. Both happen in one pass — every frame is read once and written once.

cineAlign is one of the cineTools, next to [cineColor](https://github.com/cpixip/cineColor) and [cineFlow](https://github.com/cpixip/cineFlow).

## Colour — working with cineColor

[cineColor](https://github.com/cpixip/cineColor) works out the primary colour correction of a film and stores it next to the material as LUTs: one for the whole film, and separate ones for the parts that need a different correction. cineAlign reads these LUTs and applies them while it writes the frames. There is no need to export corrected frames from cineColor first; the colour correction and the registration to the sprocket hole come out of the same run.

The LUTs cineAlign looks for are `csample.cube` in the input folder or in its sub-folder `_LUT`. A file named `csample_<first>-<last>.cube` (cineColor adds the group name: `csample_<first>-<last>_<group>.cube`) replaces it for the frames in that range. Frames covered by no LUT are written without colour correction, and the log says how many there are.

cineAlign reads any other 1D LUT in `.cube` format, too:

```
LUT_1D_SIZE 1024
LUT_1D_INPUT_RANGE 0.0 1.0
0.000000 0.000000 0.000000
...
```

Instead of `LUT_1D_INPUT_RANGE`, `DOMAIN_MIN` / `DOMAIN_MAX` may be given. The LUT maps code values to code values, channel by channel. 3D LUTs are not supported, and the run stops before the first frame if it meets one.

## Position — the sprocket hole

A film scanner does not always place two frames at exactly the same position. What stays fixed relative to the picture is the sprocket hole, and on an overscanned frame it is in the scan. cineAlign finds the hole in every frame and shifts the frame so that the hole always sits at the same place.

The vertical position comes from the centre of the hole. Sideways the hole is only an approximation: in Super 8 the lateral reference is the film edge opposite the perforation, and hardly any scanner records that edge. The hole is what a scan has to offer, so the horizontal alignment uses the edge of the hole that faces the picture. It helps where the film moves sideways in the scan, for instance at rough splices, where it is pushed aside in the gate for a few frames.

The two directions are switched independently; horizontal alignment is off by default. With a scanner that holds the frame steady, both can be switched off, and cineAlign only applies the colour correction.

Frames are moved by whole pixels and are not resampled. Detection calibrates itself on every frame: the open hole is the brightest area in the search strip, and its own brightness is the reference. The normal position of the hole — its centre, its height and the edge facing the picture — is measured once on frames from the middle of the film and stored with the material. A frame in its normal position is not moved, and nothing in the detection is tied to a particular scanner or overscan.

### Normal 8

On Normal 8 the holes sit on the frame line, one above and one below the picture, and a scan of one frame often cuts both of them off at the image border. The cut-off edge is then the image border and says nothing about the position of the film. With the film format set to **Normal 8**, cineAlign measures the gap between the two holes instead — from the lower edge of the upper hole to the upper edge of the lower one. Both are real hole edges however the holes are cut, and the gap lies about level with the picture centre. The search area is then a strip through both holes over the full image height. Sideways, the mean of the edges of both holes is used.

If no gap of the normal height is found — bright picture content reaching a hole, a damaged hole, only one hole in the scan — the centre is taken from one edge of the gap and its normal height. In a frame where picture and holes run into one white area, nothing can be measured, and the frame stays where it is.

> **Note:** the alignment needs reversal film. The hole is found because the film around it is dark; on negative film, or on any film with a clear base in the perforation band, the method does not work.

## The two programs

| | |
|---|---|
| **cineAlignQt.py** | the program with a window. Shows the material, lets you place the search area on the sprocket hole, shows what is found in each frame and the shift over the whole reel, and starts the run. |
| **cineAlign.py** | the same run from the console, without a window. It uses the search area and the switches that cineAlignQt stored with the material. |

## What goes in, what comes out

Input is scanned frames — TIFF, PNG or JPG, 8 or 16 bit. A folder is read in one of two ways:

- A folder with frames in it is a single scene. Sub-folders inside it are not looked at.
- A folder without frames of its own is a project. Its scenes are the folders one level below, and the output mirrors them. Deeper levels are not searched.

The folders the cineTools create themselves — `_LUT`, `_cineAlign`, `_cineColor`, `_clips`, `_snapshots` — are never taken as scenes. Video files are skipped, with a note. If a folder holds frames and scene folders at the same time, cineAlign asks whether to use only the frames in the folder itself, or to stop.

The frame number is read from the digits at the end of the file name. A LUT for part of the film is assigned by frame numbers, so cineAlign checks that the assignment is unique: every frame needs a number, and no number may occur twice, within a scene or across scenes. Gaps in the numbering are accepted.

The output carries the frame number: `Scene00000955.tif` becomes `frame_00000955.tif`, as in the other cineTools. Output is always TIFF, at the bit depth of the input. By default it goes to `02_align` next to the input folder; if that folder already holds frames, cineAlign asks before writing.

Two small files are written alongside the frames:

- `_cineAlign/cineAlign.json` in the input folder — the film format, the search area, the two alignment switches (vertical, horizontal) and the measured normal position of the hole (on Normal 8, of the gap). They belong to the material, since they depend on how it was scanned.
- `cineAlign_run.json` in the output folder — what the run did: film format, search area, alignment, LUTs, number of frames.

## Installation

cineAlign is a set of Python scripts; put all of them in one folder. Some of them, such as `cinemedia.py` and `cubeLut.py`, are shared with the other cineTools, and each tool comes with its own copy. If Python loads an older copy — from another folder earlier in its search path, for instance — cineAlign says so at start and names the file.

It needs Python 3.11 or newer and three packages; a fourth, `tifffile`, is optional:

```
pip install numpy opencv-python PyQt5
```

| package | used for |
|---|---|
| `numpy` | all the arithmetic |
| `opencv-python` | reading and writing the frames, shifting them |
| `PyQt5` | the window of cineAlignQt; `cineAlign.py` runs without it |
| `tifffile` | faster reading of TIFF (optional) |

Then start it:

```
python cineAlignQt.py
```

## A first run

1. Drop the folder with your frames, or the project folder, on the window and name an output folder. With 50000 frames, reading the folder takes a little while. The log then lists the scenes and the LUTs found with the material.
2. If the scanner holds the frame steady, switch the alignment off and skip this step. Otherwise choose the film format next to **Default** (Super 8 or Normal 8; it is stored with the material) and place the search area on the sprocket hole — on Normal 8, on both holes: drag its edges, or drag inside it to move it. For horizontal alignment it has to lie inside the hole, with its right border left of the hole's edge — on a mirrored scan, with the hole on the right, the other way round.
3. Press the space bar: the reel plays, and you see the detected sprocket position frame by frame. Pressing space again stops it. The lines in the picture show what is found in the current frame, the plot below shows the shift of every frame visited so far. Keys `1` and `2` switch between the frame as scanned and the frame as it will be written.
4. Press **Start**. The output folder is shown once more for confirmation, then every frame is written. While the run goes on, the window shows the frame just written, about once a second, and the view stays on the result; the plot below fills in with the shift of every frame processed so far.

For scanners that deliver the frames upside down, **Flip** (key `y`) turns the display over; detection, search area and output are not affected.

The line at the bottom of the window lists the keys.

## Status

This is version 2.8: working software that one person uses on his own films, published in the hope that it is useful to others.

**No support is promised.** Bug reports are welcome and will be read.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).

Commercial licences are available for use cases the GPL does not cover.
Enquiries: license@pixelcircus.com

Copyright (C) 2026 Dr. R. Henkel
