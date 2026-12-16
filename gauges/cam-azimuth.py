#!/usr/bin/env python3
"""cam-azimuth: measure each camera's azimuth around the performer from the picture.

Standalone component. Runs 3D body-pose estimation on each camera's live feed,
works out which way the performer's torso faces relative to that camera, and
reports the camera's azimuth on the guide's scale: 0 deg = where the person
faces, counted clockwise to their right (90 = their right side, 180 = behind).

    cam-azimuth NODE:ROT[:LABEL] [NODE:ROT[:LABEL] ...]
      NODE   /dev/videoN of the camera
      ROT    cw | ccw | none  (how the picture is turned upright, as in cameras.conf)
      LABEL  name shown on screen (default cam1, cam2, ...)

The first camera is camera 1 (the input). Every camera is also shown relative
to camera 1, as the guide's diagram does, and every pair is checked for the
45 deg minimum separation.

Windows: one live view per camera (skeleton, reading) + one top-down diagram.
Stdout: one JSON line per second with every camera's reading.
Buttons under each camera's picture:
  RECORD / STOP  record that camera alone (takes/<label>_<time>.mp4: H.264 High,
                 1080p in the orientation shown, 30 fps constant, 30 Mbps)
  rotate 90      turn the picture 90 deg clockwise (landscape -> portrait -> upside down)
  save mount     save the orientation shown to cameras.conf (cw / ccw / none)
  set mark       starts a 5 s countdown, then marks where you stand on EVERY camera; each window
                 then shows whether you are back on that mark: left/right, closer/further,
                 head height (OK / XX). The countdown and mark status also go into the JSON
                 lines on stdout, so a separate tool can speak them.
Keys (any window): r record ALL cameras together as one set (takes/set_<time>_<label>.mp4),
r again to stop all; q quit (finishes any recording first).

Setup: run ../setup.sh once (conda environment + pose model).

Limits (to be measured): the pose model is least sure about left/right when it
sees the person from behind (around 180 deg); readings carry a confidence.
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from camlist import run_lock
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.realpath(__file__))
MODEL = os.path.join(HERE, "models", "pose_landmarker_full.task")
TAKES = os.path.join(HERE, "takes")
CONF = os.path.join(HERE, "cameras.conf")
LOCK = os.path.join(HERE, "tailair-lock")
ROTS = ["none", "cw", "180", "ccw"]
ROT_VF = {"none": "null", "cw": "transpose=1", "ccw": "transpose=2", "180": "hflip,vflip"}
BAR = 46
LONG = 960  # analysis frame long side
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
LABELS = [(0, "In front"), (45, "Front-right"), (90, "Right side"), (135, "Back-right"),
          (180, "Behind"), (225, "Back-left"), (270, "Left side"), (315, "Front-left")]
GREEN, YELLOW, RED, WHITE, GREY = (80, 220, 80), (0, 220, 255), (60, 60, 255), (255, 255, 255), (150, 150, 150)


def source_args(node, label):
    """Use cam-feed's shared stream for this camera when one runs, else open the camera itself."""
    import socket
    try:
        url = open(os.path.join(HERE, "feeds", f"{label}.url")).read().strip()
        host, port = url[len("tcp://"):].split(":")
        socket.create_connection((host, int(port)), 0.5).close()
        return ["-f", "mjpeg", "-framerate", "30", "-use_wallclock_as_timestamps", "1", "-i", url]
    except (OSError, ValueError):
        return ["-f", "v4l2", "-input_format", "mjpeg", "-video_size", "1920x1080", "-framerate", "30", "-i", node]


def die_with_parent():
    """Linux: deliver SIGTERM to this child when its parent dies (PR_SET_PDEATHSIG)."""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)


def direction_name(az):
    return min(LABELS, key=lambda l: abs((az - l[0] + 180) % 360 - 180))[1]


def torso_azimuth(world):
    """Camera azimuth (deg, 0..360, clockwise to the person's right) from world landmarks.

    MediaPipe world coordinates: metres, x to the image right, y down, z away
    from the camera (smaller z = nearer). Work in the ground plane (x, z).
    """
    def p(i):
        return np.array([world[i].x, world[i].z])
    left = (p(L_SH) + p(L_HIP)) / 2   # person's left side (shoulder + hip average)
    right = (p(R_SH) + p(R_HIP)) / 2
    s = left - right                  # points to the person's left
    if np.linalg.norm(s) < 1e-6:
        return None
    s /= np.linalg.norm(s)
    fwd = np.array([s[1], -s[0]])     # person's forward (left rotated 90 deg)
    rgt = -s                          # person's right
    cam = np.array([0.0, -1.0])       # from the person toward the camera
    return math.degrees(math.atan2(cam @ rgt, cam @ fwd)) % 360


def circ_mean(angles):
    a = np.radians(angles)
    return math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) % 360


def circ_spread(angles):
    a = np.radians(angles)
    r = math.hypot(np.sin(a).mean(), np.cos(a).mean())
    return math.degrees(math.sqrt(max(0.0, -2 * math.log(max(r, 1e-9)))))  # circular std dev


class Cam:
    def __init__(self, idx, spec):
        parts = spec.split(":")
        self.node, self.rot = parts[0], parts[1] if len(parts) > 1 else "none"
        self.label = parts[2] if len(parts) > 2 else f"cam{idx + 1}"
        self.set_shape()
        self.frame, self.landmarks = None, None
        self.note, self.note_t = "", 0.0
        self.place = deque(maxlen=10)  # last ~1 s of (centre x, torso size, head y), fractions of the frame
        self.mark = None
        self.hist = deque(maxlen=15)  # last ~1.5 s of readings
        self.az, self.spread, self.vis = None, None, 0.0
        self.lock = threading.Lock()
        self.alive = True
        self.rec_path, self.rec_t0, self.last_file = None, 0.0, None
        self.rel, self.nearest = None, None  # angle from camera 1; (label, degrees) of the closest other camera
        self.restart = False

    def set_shape(self):
        self.portrait = self.rot in ("cw", "ccw")
        self.w, self.h = (LONG * 9 // 16, LONG) if self.portrait else (LONG, LONG * 9 // 16)

    def say(self, text):
        self.note, self.note_t = text, time.time()

    def rotate(self):
        if self.rec_path:
            return self.say("stop recording before rotating")
        with self.lock:
            self.rot = ROTS[(ROTS.index(self.rot) + 1) % 4] if self.rot in ROTS else "none"
            self.set_shape()
            self.frame, self.landmarks = None, None
            self.hist.clear()
            self.az, self.spread = None, None
            self.place.clear()
            self.mark = None
        self.restart = True

    def save_mount(self):
        if self.rot == "180":
            return self.say("not saved: upside down is not a mount")
        sn = None
        for line in run_lock(LOCK, "--list").splitlines():
            f = line.split("\t")
            if len(f) > 1 and f[1] == self.node:
                sn = f[0]
        if not sn:
            return self.say("not saved: serial not found")
        lines = open(CONF).read().splitlines() if os.path.exists(CONF) else []
        out, found = [], False
        for line in lines:
            q = line.split()
            if q and q[0] == sn:
                line = f"{sn:<17} {self.rot:<7} " + " ".join(q[2:])
                found = True
            out.append(line)
        if not found:
            out.append(f"{sn:<17} {self.rot:<7} {self.label}")
        open(CONF, "w").write("\n".join(out) + "\n")
        self.say(f"saved mount: {self.rot}")

    def placement(self):
        """Averaged (x, size, head) over the last second, or None."""
        with self.lock:
            p = list(self.place)
        if len(p) < 3:
            return None
        return tuple(sum(v[i] for v in p) / len(p) for i in range(3))

    def set_mark(self):
        p = self.placement()
        if p is None:
            return self.say("no person found: stand in view, then set mark")
        self.mark = p
        self.say("mark set")

    def toggle_record(self):
        """Click on this camera's window: start or stop recording it (spec: H.264 30 fps 30 Mbps)."""
        if self.rec_path:
            self.last_file, self.rec_path = self.rec_path, None
        else:
            os.makedirs(TAKES, exist_ok=True)
            self.rec_path = os.path.join(TAKES, f"{self.label}_{datetime.now():%Y%m%d_%H%M%S}.mp4")
            self.rec_t0 = time.time()
        self.restart = True  # the capture restarts with or without the recording output

    def spawn(self):
        rot = ROT_VF.get(self.rot, "null")
        src = ["ffmpeg", "-hide_banner", "-loglevel", "error", *source_args(self.node, self.label)]
        if self.rec_path:
            rw, rh = (1080, 1920) if self.portrait else (1920, 1080)
            fc = f"[0:v]{rot},split=2[a][b];[a]scale={self.w}:{self.h},fps=10[ana];[b]scale={rw}:{rh}[rec]"
            cmd = src + ["-filter_complex", fc,
                         "-map", "[rec]", "-c:v", "h264_nvenc", "-preset", "p5", "-profile:v", "high",
                         "-rc", "cbr", "-b:v", "30M", "-maxrate", "30M", "-bufsize", "60M", "-pix_fmt", "yuv420p",
                         "-r", "30", "-fps_mode", "cfr", "-g", "30", "-color_primaries", "bt709", "-color_trc", "bt709",
                         "-colorspace", "bt709", "-color_range", "tv",
                         "-movflags", "+frag_keyframe+empty_moov+default_base_moof", self.rec_path,
                         "-map", "[ana]", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        else:
            cmd = src + ["-vf", f"{rot},scale={self.w}:{self.h},fps=10", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        # die_with_parent: if cam-azimuth is killed, its ffmpeg must not keep holding the camera
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                bufsize=0, preexec_fn=die_with_parent)

    @staticmethod
    def finish(proc):
        """Stop ffmpeg cleanly ('q'), draining its output so it can finish the file."""
        try:
            proc.stdin.write(b"q")
            proc.stdin.flush()
        except OSError:
            pass
        threading.Thread(target=lambda: proc.stdout.read(), daemon=True).start()
        try:
            proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            proc.kill()

    def run(self):
        proc = self.spawn()
        opts = vision.PoseLandmarkerOptions(base_options=mp_tasks.BaseOptions(model_asset_path=MODEL),
                                            running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
        with vision.PoseLandmarker.create_from_options(opts) as lm:
            t0 = time.time()
            while self.alive:
                if self.restart:
                    self.restart = False
                    self.finish(proc)
                    proc = self.spawn()
                n = self.w * self.h * 3
                buf = b""
                while len(buf) < n:
                    chunk = proc.stdout.read(n - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                if len(buf) < n:
                    if self.restart:
                        continue
                    time.sleep(1)  # camera dropped: try again
                    proc = self.spawn()
                    continue
                if self.restart:  # rotated while reading: this frame has the old shape
                    continue
                rgb = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                          int((time.time() - t0) * 1000))
                with self.lock:
                    self.frame = rgb
                    self.landmarks = res.pose_landmarks[0] if res.pose_landmarks else None
                    if self.landmarks:
                        L = self.landmarks
                        sh_y, hip_y = (L[L_SH].y + L[R_SH].y) / 2, (L[L_HIP].y + L[R_HIP].y) / 2
                        cx = (L[L_SH].x + L[R_SH].x + L[L_HIP].x + L[R_HIP].x) / 4
                        self.place.append((cx, abs(hip_y - sh_y), L[0].y))
                    else:
                        self.place.clear()
                    if res.pose_world_landmarks:
                        w = res.pose_world_landmarks[0]
                        vis = min(res.pose_landmarks[0][i].visibility for i in (L_SH, R_SH, L_HIP, R_HIP))
                        a = torso_azimuth(w)
                        if a is not None and vis > 0.3:
                            self.hist.append(a)
                        self.vis = vis
                    if len(self.hist) >= 5:
                        self.az, self.spread = circ_mean(list(self.hist)), circ_spread(list(self.hist))
                    elif not res.pose_world_landmarks:
                        self.hist.clear()
                        self.az, self.spread = None, None
        self.finish(proc)


def framing(lms):
    """(head_ok, feet_ok) from 2D landmarks: whole head plus hair room inside the frame; both ankles visible."""
    if not lms:
        return None, None
    nose, ls, rs = lms[0], lms[L_SH], lms[R_SH]
    sh_y = (ls.y + rs.y) / 2
    head_top = nose.y - 0.9 * max(sh_y - nose.y, 0.02)  # crown + hair above the nose
    xs = [lms[i].x for i in (0, 7, 8)]  # nose, ears
    head_ok = head_top > 0.01 and min(xs) > 0.01 and max(xs) < 0.99 and nose.visibility > 0.5
    feet = [lms[i] for i in (27, 28)]
    feet_ok = all(f.visibility > 0.5 and 0.0 < f.y < 0.99 for f in feet)
    return head_ok, feet_ok


def checklist(img, cam, x, y):
    """Small per-camera placement checklist; returns rows drawn."""
    with cam.lock:
        lms = cam.landmarks
    head_ok, feet_ok = framing(lms)
    rows = []
    if cam.rel is not None:
        rows.append((True, f"angle {cam.rel:5.1f} deg from cam 1  ({direction_name(cam.rel)})"))
    if cam.nearest:
        lab, d = cam.nearest
        rows.append((d >= 45, f"nearest camera {lab}: {d:4.0f} deg  {'(>= 45)' if d >= 45 else 'TOO CLOSE, need 45'}"))
    if head_ok is not None:
        rows.append((head_ok, "head + hair in frame" if head_ok else "head cut off: tilt/move camera"))
        rows.append((feet_ok, "feet in frame" if feet_ok else "feet not visible"))
    if cam.spread is not None:
        rows.append((cam.spread < 8, "reading steady" if cam.spread < 8 else "reading unsteady: face cam 1, hold still"))
    for ok, text in rows:
        put(img, ("OK  " if ok else "XX  ") + text, (x, y), GREEN if ok else RED, 0.5, 1)
        y += 22
    mark_rows(img, cam, x, cam.h - 120)
    return rows


def mark_status(cam):
    """None (no mark), "absent" (no person), or (on, rows, dx, ds, dh). Screen directions."""
    if cam.mark is None:
        return None
    now = cam.placement()
    if now is None:
        return "absent"
    (mx, ms, mh), (nx, ns, nh) = cam.mark, now
    dx, ds, dh = nx - mx, (ns - ms) / ms if ms else 0.0, nh - mh
    rows = [(abs(dx) < 0.03, "left/right", "OK" if abs(dx) < 0.03 else f"move {'<-' if dx > 0 else '->'} {abs(dx) * 100:.0f}%"),
            (abs(ds) < 0.08, "distance", "OK" if abs(ds) < 0.08 else ("step back" if ds > 0 else "step closer") + f" {abs(ds) * 100:.0f}%"),
            (abs(dh) < 0.03, "head height", "OK" if abs(dh) < 0.03 else ("lower" if dh < 0 else "higher") + f" by {abs(dh) * 100:.0f}%")]
    return all(ok for ok, _, _ in rows), rows, dx, ds, dh


def mark_json(cam):
    st = mark_status(cam)
    if st is None:
        return None
    if st == "absent":
        return {"on": False, "absent": True}
    on, _, dx, ds, dh = st
    return {"on": on, "dx": round(dx, 3), "ds": round(ds, 3), "dh": round(dh, 3)}


def mark_rows(img, cam, x, y):
    """You against your mark, as this camera sees it. Directions are as seen on this screen."""
    st = mark_status(cam)
    if st is None:
        put(img, "no mark set: press set mark (5 s countdown)", (x, y + 44), GREY, 0.55, 1)
        return
    if st == "absent":
        put(img, "MARK: no person found", (x, y + 44), RED, 0.7, 2)
        return
    on, rows = st[0], st[1]
    put(img, "ON MARK" if on else "OFF MARK", (x, y), GREEN if on else RED, 0.8, 2)
    for ok, name, text in rows:
        y += 26
        put(img, f"{'OK' if ok else 'XX'}  {name}: {text}", (x, y), GREEN if ok else RED, 0.6, 2)


def put(img, s, org, color, scale=0.6, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def view(cam):
    with cam.lock:
        if cam.frame is None:
            img = np.full((cam.h, cam.w, 3), 30, np.uint8)
            put(img, "waiting for video", (20, cam.h // 2), GREY)
            return img
        img = cv2.cvtColor(cam.frame, cv2.COLOR_RGB2BGR)
        lms = cam.landmarks
        az, spread, vis = cam.az, cam.spread, cam.vis
    if lms:
        pts = {i: (int(l.x * cam.w), int(l.y * cam.h)) for i, l in enumerate(lms)}
        for a, b in [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP)]:
            cv2.line(img, pts[a], pts[b], GREEN, 3)
        cv2.circle(img, pts[L_SH], 8, (255, 160, 0), -1)  # person's LEFT shoulder: blue
        cv2.circle(img, pts[R_SH], 8, (0, 120, 255), -1)  # person's RIGHT shoulder: orange
    put(img, cam.label, (12, 30), WHITE, 0.8, 2)
    if cam.rec_path:
        s = int(time.time() - cam.rec_t0)
        cv2.circle(img, (cam.w - 24, 24), 11, RED, -1)
        put(img, f"REC {s // 60:02d}:{s % 60:02d}", (12, cam.h - 16), RED, 0.9, 2)
    elif cam.note and time.time() - cam.note_t < 4:
        put(img, cam.note, (12, cam.h - 16), GREEN, 0.7, 2)
    else:
        put(img, "r: record all" + (f"  | saved {os.path.basename(cam.last_file)}" if cam.last_file else ""),
            (12, cam.h - 16), WHITE, 0.6, 1)
    if az is None:
        put(img, "no person found" if not lms else "reading...", (12, 62), GREY)
    else:
        c = GREEN if spread < 8 else YELLOW if spread < 20 else RED
        put(img, f"azimuth {az:5.1f} deg  {direction_name(az)}", (12, 62), c, 0.7, 2)
        put(img, f"steadiness +/-{spread:4.1f} deg   visibility {vis:.2f}", (12, 90), c, 0.55)
    checklist(img, cam, 12, 122)
    return img


def diagram(cams, size=620):
    img = np.full((size, size, 3), 245, np.uint8)
    cx, cy, R = size // 2, size // 2 + 10, int(size * 0.36)
    put_d = lambda s, org, color=(40, 40, 40), sc=0.5, t=1: cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, color, t, cv2.LINE_AA)
    put_d("0 deg is where the person faces; count clockwise to their right", (14, 26), sc=0.5, t=1)
    cv2.circle(img, (cx, cy), R, (190, 190, 190), 1, cv2.LINE_AA)
    for deg, name in LABELS:
        r = math.radians(deg)
        x, y = int(cx + (R + 34) * math.sin(r)), int(cy - (R + 34) * math.cos(r))
        put_d(f"{deg}", (x - 14, y), (120, 120, 120), 0.45)
    cv2.circle(img, (cx, cy), 22, (215, 215, 215), -1)
    cv2.arrowedLine(img, (cx, cy), (cx, cy - 70), (200, 90, 30), 3, tipLength=0.2)
    put_d("person", (cx - 26, cy + 42), (90, 90, 90), 0.45)
    ref = cams[0].az
    readings = []
    for c in cams:
        c.rel = None if c.az is None else (c.az if len(cams) == 1 or ref is None else (c.az - ref) % 360)
    for c in cams:
        if c.rel is None:
            c.nearest = None
            continue
        others = [(o.label, abs((c.rel - o.rel + 180) % 360 - 180)) for o in cams if o is not c and o.rel is not None]
        c.nearest = min(others, key=lambda t: t[1]) if (c.rel is not None and others) else None
    for c in cams:
        if c.az is None:
            continue
        # camera 1 at 0, as in the guide; with a single camera show its absolute reading
        rel = c.az if len(cams) == 1 or ref is None else (c.az - ref) % 360
        readings.append((c, rel))
        r = math.radians(rel)
        x, y = int(cx + R * math.sin(r)), int(cy - R * math.cos(r))
        cv2.circle(img, (x, y), 16, (60, 60, 60), -1)
        cv2.line(img, (x, y), (int(x + (cx - x) * 0.18), int(y + (cy - y) * 0.18)), (60, 60, 60), 3)
        put_d(f"{c.label} {rel:.0f}", (x - 30, y - 22), (20, 20, 20), 0.55, 2)
    y = size - 16 - 22 * max(0, len(readings) * (len(readings) - 1) // 2 - 1)
    worst = None
    for i in range(len(readings)):
        for j in range(i + 1, len(readings)):
            d = abs((readings[i][1] - readings[j][1] + 180) % 360 - 180)
            ok = d >= 45
            worst = d if worst is None else min(worst, d)
            put_d(f"{readings[i][0].label} - {readings[j][0].label}: {d:5.1f} deg  {'OK' if ok else 'TOO CLOSE (<45)'}",
                  (14, y), (30, 140, 30) if ok else (40, 40, 220), 0.5, 2)
            y += 22
    if len(readings) < len(cams):
        put_d("waiting for every camera to see the person", (14, size - 40 - 22 * len(readings)), (120, 120, 120), 0.5)
    # banner: is the whole set placed right?
    fixes = []
    for c in cams:
        with c.lock:
            head_ok, feet_ok = framing(c.landmarks)
        if c.rel is None:
            fixes.append(f"{c.label}: no person")
        else:
            if c.nearest and c.nearest[1] < 45:
                fixes.append(f"{c.label}-{c.nearest[0]} {c.nearest[1]:.0f} deg")
            if head_ok is False:
                fixes.append(f"{c.label}: head cut")
    fixes = list(dict.fromkeys(fixes))
    ok = not fixes and len(readings) == len(cams)
    cv2.rectangle(img, (0, 34), (size, 64), (60, 170, 60) if ok else (60, 60, 210), -1)
    put_d("SET OK: every pair >= 45 deg, heads in frame" if ok else "FIX: " + ", ".join(fixes)[:80],
          (12, 56), (255, 255, 255), 0.55, 2)
    return img, readings


def main():
    specs = sys.argv[1:]
    if not specs:
        print(__doc__)
        return 2
    cams = [Cam(i, s) for i, s in enumerate(specs)]
    for c in cams:
        threading.Thread(target=c.run, daemon=True).start()
    last = 0.0
    hooked = set()
    bars = {}  # label -> (picture height, width) as shown
    count = {"end": None}  # set-mark countdown: time when every camera gets marked

    def on_mouse(ev, x, y, fl, cam):
        if ev != cv2.EVENT_LBUTTONDOWN or cam.label not in bars:
            return
        ph, pw = bars[cam.label]
        if y < ph:
            return
        i = x * 4 // pw
        if i >= 3:
            count["end"] = time.time() + 5
            return
        (cam.toggle_record, cam.rotate, cam.save_mount)[i]()
    while any(c.alive for c in cams):
        for c in cams:
            v = view(c)
            k = 640 / max(v.shape[:2])
            v = cv2.resize(v, (int(v.shape[1] * k), int(v.shape[0] * k)))
            ph, pw = v.shape[:2]
            bar = np.full((BAR, pw, 3), 40, np.uint8)
            bw = pw // 4
            rec = bool(c.rec_path)
            for i, (t, col) in enumerate([("STOP" if rec else "RECORD", (40, 40, 200) if rec else (60, 120, 60)),
                                          ("rotate 90", (80, 80, 80)), ("save mount", (80, 80, 80)),
                                          ("set mark", (150, 90, 30))]):
                cv2.rectangle(bar, (i * bw + 3, 4), (i * bw + bw - 3, BAR - 4), col, -1)
                cv2.putText(bar, t, (i * bw + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
            bars[c.label] = (ph, pw)
            cv2.imshow(f"azimuth {c.label}", np.vstack([v, bar]))
            if c.label not in hooked:
                cv2.setMouseCallback(f"azimuth {c.label}", on_mouse, c)
                hooked.add(c.label)
        countdown = None
        if count["end"] is not None:
            left = count["end"] - time.time()
            if left <= 0:
                count["end"] = None
                for c in cams:
                    c.set_mark()
            else:
                countdown = int(left) + 1
                for c in cams:
                    c.say(f"marking in {countdown}")
        d, readings = diagram(cams)
        cv2.imshow("azimuth diagram", d)
        if time.time() - last >= 1.0:
            last = time.time()
            print(json.dumps({"t": round(time.time(), 1), "countdown": countdown, "cameras": [
                {"label": c.label, "node": c.node, "azimuth": None if c.az is None else round(c.az, 1),
                 "relative_to_cam1": next((round(r, 1) for cc, r in readings if cc is c), None),
                 "steadiness_deg": None if c.spread is None else round(c.spread, 1),
                 "visibility": round(c.vis, 2), "mark": mark_json(c)} for c in cams]}), flush=True)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):  # record all cameras together (multi-angle set), or stop all
            if any(c.rec_path for c in cams):
                for c in cams:
                    if c.rec_path:
                        c.toggle_record()
            else:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                os.makedirs(TAKES, exist_ok=True)
                for c in cams:
                    c.rec_path = os.path.join(TAKES, f"set_{stamp}_{c.label}.mp4")
                    c.rec_t0 = time.time()
                    c.restart = True
    for c in cams:
        c.alive = False
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
