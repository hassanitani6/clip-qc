# clip-qc

Find the soft, noisy and shaky clips in a batch of video before you start editing. `clip-qc` scores every clip for
focus, shadow noise and camera jitter, compares each one with the rest of the batch, and flags the ones worth a
second look.

![Four synthetic demo clips with their scores: sharp (ok), soft (flagged soft), shaky (flagged shaky) and a smooth pan (ok)](docs/demo.png)

A smooth, deliberate pan is not flagged: jitter is the camera path's wobble around its own one-second average, so
pans and tracking moves score low while handheld bob and vibration score high. Everything runs on your computer;
nothing is uploaded.

## Install

Python 3.11 or newer, and [ffmpeg](https://ffmpeg.org) (which provides `ffmpeg` and `ffprobe`):

```bash
# macOS: brew install ffmpeg    Ubuntu/Debian: sudo apt install ffmpeg    Windows: winget install Gyan.FFmpeg
uv tool install git+https://github.com/hassanitani6/clip-qc
# or: pipx install git+https://github.com/hassanitani6/clip-qc
```

The only Python dependency is numpy, so the install is small (about 22 MB).

## Try it

```bash
clip-qc demo                       # -> clip-qc-demo/, four synthetic clips: sharp, soft, shaky and pan
clip-qc score clip-qc-demo         # -> clip-qc.json
```

prints:

```text
[1/4] pan.mkv
[2/4] shaky.mkv
[3/4] sharp.mkv
[4/4] soft.mkv
4 clip(s) scored, 2 flagged -> clip-qc.json
  soft.mkv: soft
  shaky.mkv: shaky
```

Then point it at your own footage: `clip-qc score path/to/card/ -o day1.csv` (add `--recursive` for sub-folders).

## What the numbers mean

| Field | Meaning |
|---|---|
| `focus` | How much fine detail the sharpest parts of the frame have (higher is sharper). Measured on three frames, at 20 %, 50 % and 80 % through the clip, read at 1920 px wide, as the 90th percentile of detail across a 9 x 16 grid of tiles, so a sharp subject against a blurred background still counts as sharp. |
| `noise` | Grain in the flat, dark parts of the frame, where it shows first (higher is noisier). |
| `jitter` | Camera wobble, as the typical distance the picture moves away from its smoothed path, in % of the frame width. Measured on every frame at 25 fps (`--fps`). |
| `flags` | `soft`: focus below 40 % of the batch's median. `noisy`: noise more than twice the batch's median (and above 2). `shaky`: jitter above 0.5 % (`--shaky-above`). |
| `warnings` | Reasons a score can't be trusted: `no detail` (a flat, black or blank picture, which can't be ranked) and `small source` (shorter side under 360 px). Warnings are also printed. |

`focus` and `noise` are relative: compare clips from the same camera and settings, not across cameras. Flags are
prompts to look at a clip, not verdicts; a clip that is soft on purpose will still be flagged. If most of a batch
has no detail at all (the median focus is 0), nothing can be called soft by comparison; those clips carry the
`no detail` warning instead.

## Commands

| Command | What it does |
|---|---|
| `score CLIPS_OR_FOLDERS...` | Scores every video and writes one report, JSON (default `clip-qc.json`) or CSV (`-o report.csv`). Options: `--sort flags/focus/noise/jitter`, `--no-shake` (skip jitter; much faster on long clips), `--shaky-above`, `--fps`, `--recursive`, `--overwrite`. |
| `demo` | Writes four synthetic clips to `clip-qc-demo/` (`-o` for another folder). |
| `doctor` | An environment report for bug reports, with your user name and home folder removed. |

Video types: MP4, MOV, M4V, MKV, AVI, WebM, MTS/M2TS, MPG and WMV. Only those container formats are opened, whatever
the file is called. Pictures larger than 16384 px a side, taller than 4:1 or too wide to measure are refused before
decoding. Hidden files are skipped. Clips are only read, never changed, and nothing is written beside them.

### The report

```json
{"tool": "clip-qc 0.1.0",
 "clips": [{"clip": "soft.mkv", "path": "clip-qc-demo/soft.mkv", "duration": 4.0,
            "focus": 1.4, "noise": 0.07, "dark_tiles": 7, "jitter": 0.0, "warnings": [], "flags": ["soft"]}],
 "skipped": []}
```

`path` is the clip's path as you gave it on the command line. Clips that can't be read are listed under `skipped`
with the reason, the others are still scored, and the exit code is 1. The CSV has the same columns, with flags
separated by spaces and warnings by semicolons. A CSV cell that starts with `=`, `+`, `-` or `@` (for example a
clip called `-take2.mp4`) gets a leading `'` so spreadsheets show it as text instead of running it as a formula.

### Safety

- An existing report is never replaced without `--overwrite`, and the report can never replace one of the clips.
- Inputs and the report name are checked, and the report folder created and tested for writing, before any work
  starts; problems are reported as plain messages. A clip that can't be read is skipped and listed; the rest are
  still scored.
- The report is written to a hidden, uniquely named `.part` file beside it and renamed when complete, so Ctrl-C or
  an error never leaves a half-written file. A hard kill (power loss, `kill -9`) can leave that `.part` file
  behind; it is safe to delete.
- Each clip is handed to ffmpeg as a local file path, with network access turned off and only ordinary video
  formats allowed, so an oddly named file, or a playlist or concat list disguised as a video, can't make ffmpeg read
  anything else or connect anywhere.
- Every ffmpeg run has a time limit (2 minutes per frame read, or 1 minute without a new frame while measuring
  motion) and a cap on its output, so a damaged or hostile file can't hang the run or fill memory. Motion is
  measured on at most 6 hours of a clip.
- File names and ffmpeg messages are printed with control characters replaced by `?`.

## Limits

- Heavy grain or a very dark, flat picture can read as jitter, because there is little real detail for the motion
  measurement to follow; check the clip before discarding it.
- Rolling-shutter wobble and very fast shake (faster than half the `--fps` rate) are only partly captured.
- `noise` is measured after scaling the frame to 1920 px wide, so footage smaller than that reads as less noisy
  than it is.
- Jitter on a long clip is one figure for the whole clip; split long takes if you want to find the shaky part.

## Licence

MIT. See [LICENSE](LICENSE). The only Python dependency is numpy (BSD). ffmpeg is a separate program you install
yourself; clip-qc runs it but does not include or modify it.
