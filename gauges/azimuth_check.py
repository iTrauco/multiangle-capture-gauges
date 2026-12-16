#!/usr/bin/env python3
"""Estimate each camera's azimuth around the performer from a set of recordings of one take.

Usage:
  azimuth_check.py CLIP [CLIP ...] [--cam1 SUBSTRING] [--out DIR] [--samples N] [--mirrored SUBSTRING ...]

Camera 1 (the input) is the clip whose name contains --cam1 (default "Tiny 2"), else the first clip.
Azimuth follows the task form: 0 deg is the direction the person faces (camera 1), counted clockwise
toward the person's right side, snapped to 45 deg steps.

How: the clips are lined up on their audio (the clap), then sampled at the same instants. In each
sample a pose model finds the person's shoulders in 3D, which gives the direction the person faces
relative to that camera. A camera's azimuth is that direction compared with camera 1's at the same
instant; the circular median over the take is reported. A face that is not visible means the camera
is behind the person, which settles front against back.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "pose_landmarker_full.task"
STEPS = [0, 45, 90, 135, 180, 225, 270, 315]
LABEL = {0: "In front", 45: "Front-right", 90: "Right side", 135: "Back-right",
         180: "Behind", 225: "Back-left", 270: "Left side", 315: "Front-left"}
SEES = {0: "their face, straight on", 45: "their face and right side", 90: "their right profile",
        135: "their back and right side", 180: "their back", 225: "their back and left side",
        270: "their left profile", 315: "their face and left side"}
L_SH, R_SH, NOSE, L_EYE, R_EYE = 11, 12, 0, 2, 5


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def circ_median(angles: list[float]) -> float:
    """The angle that minimises the summed angular distance to all others (robust to a few bad reads)."""
    if not angles:
        return float("nan")
    best, best_cost = angles[0], float("inf")
    for c in angles:
        cost = sum(abs(wrap180(a - c)) for a in angles)
        if cost < best_cost:
            best, best_cost = c, cost
    return best % 360.0


def circ_spread(angles: list[float], centre: float) -> float:
    return float(np.median([abs(wrap180(a - centre)) for a in angles])) if angles else float("nan")


def snap(a: float) -> int:
    return min(STEPS, key=lambda s: abs(wrap180(a - s)))


def written(form_az: int) -> str:
    """The 'angle you write down' wording, from where you stand behind camera 1."""
    if form_az == 0:
        return "0° front"
    if form_az == 180:
        return "180° behind"
    return f"{form_az}° left" if form_az < 180 else f"{360 - form_az}° right"


@dataclass
class Clip:
    path: Path
    name: str
    fps: float = 30.0
    frames: int = 0
    duration: float = 0.0
    offset: float = 0.0          # seconds to add to a common time to get this clip's time
    rotate: int = 0              # cv2 rotate code index: 0 none, 1 cw, 2 ccw, 3 180
    mirrored: bool = False
    facing: dict = field(default_factory=dict)   # common time -> camera-relative azimuth (deg)
    face_vis: dict = field(default_factory=dict)
    still: np.ndarray | None = None


def probe(c: Clip) -> None:
    cap = cv2.VideoCapture(str(c.path))
    c.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    c.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    c.duration = c.frames / c.fps if c.fps else 0.0
    cap.release()


def audio_env(path: Path, rate: int = 1000) -> np.ndarray | None:
    """A 1 kHz loudness envelope of the clip's audio, or None when it has none."""
    try:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "-"], capture_output=True, check=True, timeout=120).stdout
    except Exception:
        return None
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if a.size < 16000:
        return None
    a = np.abs(a)
    n = a.size // 16
    env = a[: n * 16].reshape(n, 16).max(axis=1)
    env = env - np.median(env)
    env[env < 0] = 0
    return env


def align(clips: list[Clip]) -> str:
    """Offsets from the audio (the clap is the loudest sharp event). Falls back to 0 for all."""
    envs = [audio_env(c.path) for c in clips]
    ref = envs[0]
    if ref is None or any(e is None for e in envs):
        return "no audio in every clip: assumed they started together"
    notes = []
    for c, e in zip(clips[1:], envs[1:]):
        n = 1 << int(math.ceil(math.log2(len(ref) + len(e))))
        corr = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(e, n)), n)
        lag = int(np.argmax(corr))
        if lag > n // 2:
            lag -= n
        # ref[t] ~ e[t - lag]  =>  clip time = ref time - lag/1000
        c.offset = -lag / 1000.0
        notes.append(f"{c.name}: {c.offset:+.3f} s")
    return "lined up on audio: " + ", ".join(notes)


def frame_at(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    ok, f = cap.read()
    return f if ok else None


ROT = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]


def prep(f: np.ndarray, c: Clip) -> np.ndarray:
    if ROT[c.rotate] is not None:
        f = cv2.rotate(f, ROT[c.rotate])
    if c.mirrored:
        f = cv2.flip(f, 1)
    h, w = f.shape[:2]
    s = 960.0 / max(h, w)
    return cv2.resize(f, (int(w * s), int(h * s))) if s < 1 else f


def detect(lm: vision.PoseLandmarker, f: np.ndarray):
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    r = lm.detect(img)
    if not r.pose_world_landmarks:
        return None
    return r.pose_world_landmarks[0], r.pose_landmarks[0]


def choose_rotation(lm, cap, c: Clip) -> None:
    """Portrait footage stored sideways: keep the rotation under which a person is found most surely."""
    best, best_score = 0, -1.0
    ts = [c.duration * k for k in (0.3, 0.5, 0.7)]
    for rot in range(4):
        c.rotate = rot
        score = 0.0
        for t in ts:
            f = frame_at(cap, t)
            if f is None:
                continue
            d = detect(lm, prep(f, c))
            if d is not None:
                _w, img = d
                score += img[L_SH].visibility + img[R_SH].visibility
        if score > best_score:
            best, best_score = rot, score
    c.rotate = best


def facing_angle(world, img) -> tuple[float, float] | None:
    """Camera-relative azimuth: 0 when the person faces this camera, +90 when it sees their right profile."""
    l, r = world[L_SH], world[R_SH]
    if min(img[L_SH].visibility, img[R_SH].visibility) < 0.3:
        return None
    dx, dz = l.x - r.x, l.z - r.z            # right shoulder -> left shoulder, seen from above
    if math.hypot(dx, dz) < 0.05:
        return None
    a = math.degrees(math.atan2(-dx, dz)) + 90.0
    face = max(img[NOSE].visibility, (img[L_EYE].visibility + img[R_EYE].visibility) / 2)
    front = face >= 0.5
    a = wrap180(a)
    if front and abs(a) > 100:
        a += 180.0
    elif not front and abs(a) < 80:
        a += 180.0
    return a % 360.0, face


def analyse(clips: list[Clip], samples: int) -> tuple[float, float]:
    opts = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                        min_pose_detection_confidence=0.4)
    # The span every clip covers, on camera 1's clock.
    start = max(0.0, max(-c.offset for c in clips)) + 0.5
    end = min(c.duration - c.offset for c in clips) - 0.5
    if end - start < 1.0:
        raise SystemExit(f"the clips overlap for only {max(0.0, end - start):.1f} s once lined up")
    times = list(np.linspace(start, end, samples))
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for c in clips:
            cap = cv2.VideoCapture(str(c.path))
            choose_rotation(lm, cap, c)
            mid = frame_at(cap, (start + end) / 2 + c.offset)
            c.still = prep(mid, c) if mid is not None else None
            for t in times:
                f = frame_at(cap, t + c.offset)
                if f is None:
                    continue
                d = detect(lm, prep(f, c))
                if d is None:
                    continue
                fa = facing_angle(*d)
                if fa is not None:
                    c.facing[t], c.face_vis[t] = fa
            cap.release()
    return start, end


def report(clips: list[Clip], align_note: str, span: tuple[float, float], out: Path) -> dict:
    cam1 = clips[0]
    rows = []
    for i, c in enumerate(clips, 1):
        if i == 1:
            rel = [0.0] * len(c.facing)
        else:
            common = [t for t in c.facing if t in cam1.facing]
            # Camera N's azimuth = how far round from camera 1, clockwise toward the person's right.
            rel = [(cam1.facing[t] - c.facing[t]) % 360.0 for t in common]
        az = circ_median(rel) if rel else float("nan")
        spread = circ_spread(rel, az) if rel else float("nan")
        n = len(rel)
        conf = "none" if n == 0 else "high" if n >= 12 and spread <= 15 else "medium" if n >= 6 and spread <= 30 else "low"
        form = snap(az) if n else None
        rows.append({"camera": i, "file": c.path.name, "name": c.name, "raw_deg": None if n == 0 else round(az, 1),
                     "form_azimuth": form, "label": LABEL.get(form), "write_down": written(form) if form is not None else None,
                     "should_see": SEES.get(form), "samples": n, "spread_deg": None if n == 0 else round(spread, 1),
                     "confidence": conf, "rotation": ["none", "90 cw", "90 ccw", "180"][c.rotate],
                     "abs_facing_deg": None if not c.facing else round(circ_median(list(c.facing.values())), 1)})
    checks = []
    if len(clips) > 4:
        checks.append(("FAIL", f"{len(clips)} cameras: one set may use at most 4"))
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            ra, rb = rows[a]["raw_deg"], rows[b]["raw_deg"]
            if ra is None or rb is None:
                checks.append(("CHECK", f"cam {a+1} vs cam {b+1}: no reading for one of them"))
                continue
            sep = abs(wrap180(ra - rb))
            if sep < 45:
                checks.append(("FAIL", f"cam {a+1} vs cam {b+1}: only {sep:.0f}° apart -- same angle unless clearly different height or distance"))
            elif sep < 55:
                checks.append(("CHECK", f"cam {a+1} vs cam {b+1}: {sep:.0f}° apart, close to the 45° minimum"))
            else:
                checks.append(("OK", f"cam {a+1} vs cam {b+1}: {sep:.0f}° apart"))
    for r in rows:
        if r["confidence"] in ("low", "none"):
            checks.append(("CHECK", f"cam {r['camera']}: {r['confidence']} confidence ({r['samples']} readings, spread {r['spread_deg']}°)"))
    prompt = []
    for r in rows[1:]:
        f = r["form_azimuth"]
        if f is None:
            prompt.append(f"{r['camera'] - 1}. (no reading for camera {r['camera']})")
        elif f == 0:
            prompt.append(f"{r['camera'] - 1}. (camera {r['camera']} reads 0° -- it needs a clearly different height or distance)")
        elif f == 180:
            prompt.append(f"{r['camera'] - 1}. Move the camera 180 degrees to show the person from behind, keeping the audio the same.")
        else:
            deg, side = (f, "left") if f < 180 else (360 - f, "right")
            prompt.append(f"{r['camera'] - 1}. Move the camera {deg} degrees to the {side} to show {SEES[f]}, keeping the audio the same.")
    data = {"alignment": align_note, "span_s": [round(span[0], 2), round(span[1], 2)], "cameras": rows,
            "checks": [{"level": l, "text": t} for l, t in checks], "prompt_draft": prompt}
    out.mkdir(parents=True, exist_ok=True)
    (out / "azimuth.json").write_text(json.dumps(data, indent=2))
    md = ["# Azimuth check", "", f"{align_note}. Analysed {span[1] - span[0]:.1f} s of the take.", "",
          "| Cam | Clip | Form azimuth | Write down | Should see | Raw | Readings | Confidence |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fa = "input (0°)" if r["camera"] == 1 else (f"**{r['form_azimuth']}°** {r['label']}" if r["form_azimuth"] is not None else "--")
        md.append(f"| {r['camera']} | {r['name']} | {fa} | {r['write_down'] or '--'} | {r['should_see'] or '--'} | "
                  f"{r['raw_deg'] if r['raw_deg'] is not None else '--'}° | {r['samples']} | {r['confidence']} |")
    md += ["", "## Checks", ""] + [f"- **{l}** {t}" for l, t in checks]
    md += ["", "## Prompt draft (check against the videos before using)", ""] + [f"    {p}" for p in prompt]
    md += ["", "Camera 1 is taken as 0°: the direction the person faces. Mirrored footage swaps left and right."]
    (out / "azimuth.md").write_text("\n".join(md) + "\n")
    sheet(clips, rows, out / "contact-sheet.jpg")
    return data


def sheet(clips: list[Clip], rows: list[dict], path: Path) -> None:
    tiles = []
    for c, r in zip(clips, rows):
        f = c.still if c.still is not None else np.zeros((540, 960, 3), np.uint8)
        h, w = f.shape[:2]
        s = 540.0 / h
        f = cv2.resize(f, (int(w * s), 540))
        f = cv2.copyMakeBorder(f, 0, 0, max(0, (720 - f.shape[1]) // 2), max(0, (720 - f.shape[1] + 1) // 2), cv2.BORDER_CONSTANT)
        f = cv2.resize(f, (720, 540))
        txt = f"cam {r['camera']}: " + ("input 0" if r["camera"] == 1 else f"{r['form_azimuth']} {r['label']}" if r["form_azimuth"] is not None else "no reading")
        cv2.rectangle(f, (0, 0), (720, 44), (20, 20, 20), -1)
        cv2.putText(f, txt, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(f, r["name"][:60], (12, 528), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(f)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--cam1", default="Tiny 2", help="substring of camera 1's file name (default: Tiny 2)")
    ap.add_argument("--out", type=Path, default=None, help="where to write the report (default: next to the clips)")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--mirrored", nargs="*", default=[], help="substrings of clips whose picture is mirrored")
    a = ap.parse_args(argv)
    if len(a.clips) < 2:
        ap.error("give at least two clips of the same take")
    clips = [Clip(p, p.stem) for p in a.clips]
    first = next((c for c in clips if a.cam1 and a.cam1.lower() in c.name.lower()), clips[0])
    clips.remove(first)
    clips.insert(0, first)
    for c in clips:
        probe(c)
        c.mirrored = any(m.lower() in c.name.lower() for m in a.mirrored)
    note = align(clips)
    span = analyse(clips, a.samples)
    out = a.out or (a.clips[0].parent / "azimuth")
    data = report(clips, note, span, out)
    print((out / "azimuth.md").read_text())
    print(f"report: {out}/azimuth.md  ·  sheet: {out}/contact-sheet.jpg  ·  data: {out}/azimuth.json")
    return 1 if any(c["level"] == "FAIL" for c in data["checks"]) else 0


if __name__ == "__main__":
    sys.exit(main())
