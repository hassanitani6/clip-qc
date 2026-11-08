"""clip-qc: find the soft, noisy and shaky clips in a batch of video before you edit.

    clip-qc score CLIP_OR_FOLDER...  [-o report.json|report.csv]   score every clip, flag the outliers
    clip-qc demo                     [-o DIR]                      four synthetic clips to try it on
    clip-qc doctor                                                 environment report for bug reports
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from . import __version__

VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts", ".mpg", ".mpeg", ".wmv"}
REPORT_TYPES = {".json", ".csv"}
MAX_CLIPS = 10000
# Names Windows reserves for devices, with or without an extension ("con.json" is reserved too).
RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])$", re.IGNORECASE)
CSV_FIELDS = ("clip", "flags", "focus", "noise", "dark_tiles", "jitter", "duration", "warnings", "path")
# Spreadsheets treat cells starting with these as formulas; such cells get a leading apostrophe.
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


class CliError(Exception):
    """A problem with the user's input; printed as one clean error line."""


def reserved_on_windows(name: str) -> bool:
    """Windows ignores trailing dots and spaces and everything after the first dot when matching device names."""
    return bool(RESERVED.match(name.rstrip(" .").split(".")[0].rstrip(" ")))


def _atomic(dest: Path, write) -> None:
    """Write to a new, uniquely named temporary file beside dest, then rename it over dest, so an interrupted run
    never leaves a half-written file and never touches a file it didn't create."""
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(name)
    try:
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes owner-only files; give the usual permissions
        write(tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))
    except OSError:
        return False


def check_outputs(outs: list[Path], inputs: list[Path], overwrite: bool) -> None:
    """Refuse, before any work, outputs that would replace an input, clash with each other, already exist (without
    --overwrite), sit where a file blocks their folder, or that Windows can't create."""
    problems, seen = [], set()
    for out in outs:
        if out.parent.exists() and not out.parent.is_dir():
            problems.append(f"{out.parent} is not a folder (a file has that name)")
        if reserved_on_windows(out.name):
            problems.append(f"{out.name} is a reserved device name on Windows; choose another name")
        if out.exists() and out.is_dir():
            problems.append(f"{out} is a folder; give a file name ending in .json or .csv")
        if any(_same_file(out, i) for i in inputs):
            problems.append(f"{out} would replace an input file")
        key = str(out.resolve()).casefold()  # macOS and Windows treat names that differ only in case as one file
        if key in seen:
            problems.append(f"{out.name} would be written twice")
        seen.add(key)
    if problems:
        raise CliError("nothing was written:\n  " + "\n  ".join(problems))
    existing = [o for o in outs if o.exists()]
    if existing and not overwrite:
        raise CliError(f"{len(existing)} output file(s) already exist, so nothing was written:\n  "
                       + "\n  ".join(str(p) for p in existing[:10])
                       + "\nUse --overwrite to replace them, or choose another -o.")


def find_clips(inputs: list[Path], recursive: bool) -> list[Path]:
    """Video files from files and folders, in order, each real file once. Hidden files are skipped in folders."""
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise CliError("not found: " + ", ".join(missing))
    found, seen = [], set()
    for p in inputs:
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            cands = sorted(f for f in it if f.is_file() and f.suffix.lower() in VIDEO_TYPES
                           and not f.name.startswith("."))
        else:
            if p.suffix.lower() not in VIDEO_TYPES:
                raise CliError(f"not a video file: {p.name} (looked for {', '.join(sorted(VIDEO_TYPES))})")
            cands = [p]
        for f in cands:
            st = f.stat()
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                found.append(f)
    if len(found) > MAX_CLIPS:
        raise CliError(f"found {len(found)} clips (at most {MAX_CLIPS} per run); score folders separately")
    return found


def _cell(value):
    """A file name like '=HYPERLINK(...).mp4' would run as a formula when the CSV is opened in a spreadsheet."""
    if isinstance(value, str) and value.startswith(FORMULA_START):
        return "'" + value
    return value


def _csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        row = {**r, "flags": " ".join(r.get("flags", [])), "warnings": "; ".join(r.get("warnings", []))}
        w.writerow({k: _cell(v) for k, v in row.items()})
    return buf.getvalue()


def _clean_text(value):
    """Control characters (including terminal escape sequences) never reach the report files."""
    from .video import clean
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [_clean_text(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean_text(v) for k, v in value.items()}
    return value


def write_report(dest: Path, rows: list[dict], skipped: list[dict]) -> None:
    rows, skipped = _clean_text(rows), _clean_text(skipped)
    if dest.suffix.lower() == ".csv":
        text = _csv_text(rows)
    else:
        text = json.dumps({"tool": f"clip-qc {__version__}", "clips": rows, "skipped": skipped}, indent=2) + "\n"
    _atomic(dest, lambda tmp: tmp.write_text(text, encoding="utf-8", newline=""))


def _ready_to_write(out: Path) -> None:
    """Create the report's folder and prove a file can be written there, before spending time on the clips."""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".check")
        os.close(fd)
        os.unlink(name)
    except OSError as e:
        raise CliError(f"can't write the report in {out.parent}: {e.strerror or e}") from None


def _say(args, text: str) -> None:
    if not args.quiet:
        print(text)


def _score(args) -> int:
    from .score import flag, ordered, score_clip
    from .video import VideoError, clean, tool

    if not math.isfinite(args.fps) or not 1 <= args.fps <= 120:
        raise CliError("--fps must be between 1 and 120")
    if not math.isfinite(args.shaky_above) or args.shaky_above < 0:
        raise CliError("--shaky-above must be a number of 0 or more")
    out = args.output
    if out.suffix.lower() not in REPORT_TYPES:
        raise CliError(f"the report must end in .json or .csv (got {out.name})")
    clips = find_clips(args.inputs, args.recursive)
    if not clips:
        raise CliError("no video files found (looked for " + ", ".join(sorted(VIDEO_TYPES)) + ")")
    check_outputs([out], clips, args.overwrite)
    try:
        tool("ffmpeg")
        tool("ffprobe")
    except VideoError as e:
        raise CliError(str(e)) from None
    _ready_to_write(out)
    rows, skipped = [], []
    for i, clip in enumerate(clips, 1):
        name = clean(clip.name)
        try:
            row = score_clip(clip, fps=args.fps, shake=not args.no_shake)
        except (VideoError, OSError, MemoryError) as e:
            why = ("ran out of memory" if isinstance(e, MemoryError)
                   else clean(e.strerror or str(e)) if isinstance(e, OSError) else str(e))
            skipped.append({"clip": clip.name, "path": str(clip), "reason": why})
            print(f"[{i}/{len(clips)}] {name}: skipped ({why})", file=sys.stderr)
            continue
        rows.append(row)
        _say(args, f"[{i}/{len(clips)}] {name}")
        for w in row["warnings"]:
            print(f"  warning: {name}: {w}", file=sys.stderr)
    rows = ordered(flag(rows, args.shaky_above), args.sort)
    write_report(out, rows, skipped)
    flagged = [r for r in rows if r["flags"]]
    _say(args, f"{len(rows)} clip(s) scored, {len(flagged)} flagged -> {clean(str(out))}")
    for r in flagged:
        _say(args, f"  {clean(r['clip'])}: {', '.join(r['flags'])}")
    if skipped:
        print(f"{len(skipped)} of {len(clips)} clip(s) could not be read.", file=sys.stderr)
    return 1 if skipped else 0


def _demo(args) -> int:
    from .demo import CLIPS, write_clip
    from .video import VideoError, tool

    try:
        tool("ffmpeg")
    except VideoError as e:
        raise CliError(str(e)) from None
    outs = [args.out_dir / f"{name}.mkv" for name in CLIPS]
    check_outputs(outs, [], args.overwrite)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, dest in zip(CLIPS, outs, strict=True):
        try:
            _atomic(dest, lambda tmp, n=name: write_clip(n, tmp))
        except VideoError as e:
            raise CliError(str(e)) from None
        _say(args, f"wrote {dest}")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clip-qc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"clip-qc {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score clips and flag soft or noisy ones")
    s.add_argument("inputs", nargs="+", type=Path, help="video files or folders")
    s.add_argument("-o", "--output", type=Path, default=Path("clip-qc.json"),
                   help="report file, .json or .csv (default: clip-qc.json)")
    s.add_argument("--sort", choices=("flags", "focus", "noise", "jitter"), default="flags",
                   help="flags: flagged then softest (default); focus: softest; noise: noisiest; jitter: shakiest")
    s.add_argument("--fps", type=float, default=25.0, help="frames per second sampled for camera motion (default 25)")
    s.add_argument("--no-shake", action="store_true", help="skip the camera-motion measurement (much faster)")
    s.add_argument("--shaky-above", type=float, default=0.5,
                   help="flag clips whose jitter is above this, in %% of frame width (default 0.5)")
    s.add_argument("--recursive", action="store_true", help="look in sub-folders too")
    s.add_argument("--overwrite", action="store_true", help="replace an existing report")
    s.add_argument("-q", "--quiet", action="store_true")
    d = sub.add_parser("demo", help="write four synthetic clips to try it on")
    d.add_argument("-o", "--out-dir", type=Path, default=Path("clip-qc-demo"),
                   help="folder for the clips (default: clip-qc-demo)")
    d.add_argument("--overwrite", action="store_true")
    d.add_argument("-q", "--quiet", action="store_true")
    doc = sub.add_parser("doctor", help="environment report for bug reports")
    doc.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    try:
        if args.command == "doctor":
            from .doctor import run
            return run(as_json=args.json)
        if args.command == "demo":
            return _demo(args)
        return _score(args)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {e.strerror or e} ({e.filename or 'file'})", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; nothing half-written was left behind", file=sys.stderr)
        return 130
