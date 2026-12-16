#!/usr/bin/env python3
"""cam-ghost: live onion-skin overlay of a reference frame on one camera. Standalone component.

For pairs filmed in separate takes (Precise Action Change, Character Change):
capture take 1's starting frame, then line up take 2 live against it before
recording: same pose on the mark, same framing, camera not moved, same light.

    cam-ghost CAMERA [REFERENCE]
      CAMERA     label/serial from cameras.conf, or /dev/videoN
      REFERENCE  optional: an image, or a video file (its first frame is used;
                 add @SECONDS to pick another moment, e.g. take1.mp4@1.5)

Keys (or click the buttons):
  c  capture the live frame as the reference (saved under refs/)
  m  overlay mode: blend 50% -> outline -> difference -> off
  [ ]  overlay opacity down / up (blend mode)
  p  pose skeletons on/off (reference = magenta, live = green)
  q  quit

Readouts, all live against the reference:
  camera shift  how far the whole picture moved, in pixels (phase correlation);
                the guide's "keep the camera in the same position"
  pose match    average distance between the reference and live skeletons, as a
                percentage of body height; the guide's "match the starting pose"
  light         brightness change in percent; the guide's "keep the lighting steady"

Preview only: changes nothing on the camera, writes only reference images.
"""
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from camlist import run_lock
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.realpath(__file__))
CONF = os.path.join(HERE, "cameras.conf")
LOCK = os.path.join(HERE, "tailair-lock")
MODEL = os.path.join(HERE, "models", "pose_landmarker_full.task")
REFDIR = os.path.join(HERE, "refs")
CV_ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE}
W, H = 960, 540  # decoded landscape size before rotation
MODES = ["blend", "outline", "difference", "off"]
BODY = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
        (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]
KEYPTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
GREEN, YELLOW, RED, WHITE, MAGENTA = (80, 220, 80), (0, 220, 255), (60, 60, 255), (255, 255, 255), (230, 60, 230)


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
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)


def resolve(arg):
    conf = {}
    if os.path.exists(CONF):
        for line in open(CONF):
            p = line.split()
            if p and not p[0].startswith("#"):
                conf[p[0]] = (p[1] if len(p) > 1 else "none", p[2] if len(p) > 2 else p[0])
    nodes = {}
    for line in run_lock(LOCK, "--list").splitlines():
        sn, node, _, _ = line.split("\t")
        nodes[sn] = node
    if arg.startswith("/dev/"):
        sn = next((s for s, n in nodes.items() if n == arg), None)
        rot, label = conf.get(sn, ("none", os.path.basename(arg)))
        return arg, label, rot
    for sn, (rot, label) in conf.items():
        if arg in (sn, label) and sn in nodes:
            return nodes[sn], label, rot
    sys.exit(f"camera '{arg}' not found")


def load_reference(spec):
    """Image, or video file (first frame, or @SECONDS)."""
    path, at = spec, 0.0
    if "@" in spec:
        path, t = spec.rsplit("@", 1)
        at = float(t)
    img = cv2.imread(path)
    if img is not None:
        return img
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"cannot read reference '{spec}'")
    return img


def put(img, s, org, color, scale=0.6, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def pose_points(result, w, h):
    if not result.pose_landmarks:
        return None
    lm = result.pose_landmarks[0]
    return {i: (lm[i].x * w, lm[i].y * h, lm[i].visibility) for i in range(len(lm))}


def draw_pose(img, pts, color):
    if not pts:
        return
    for a, b in BODY:
        if pts[a][2] > 0.4 and pts[b][2] > 0.4:
            cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), color, 3, cv2.LINE_AA)


def pose_distance(ref, live):
    """Mean distance of key landmarks, as % of the reference body height (shoulder mid to ankle mid)."""
    if not ref or not live:
        return None
    sh = np.mean([[ref[11][0], ref[11][1]], [ref[12][0], ref[12][1]]], axis=0)
    an = np.mean([[ref[27][0], ref[27][1]], [ref[28][0], ref[28][1]]], axis=0)
    scale = max(np.linalg.norm(an - sh), 1.0)
    d = [np.hypot(ref[i][0] - live[i][0], ref[i][1] - live[i][1]) for i in KEYPTS
         if ref[i][2] > 0.5 and live[i][2] > 0.5]
    return None if len(d) < 5 else 100.0 * float(np.mean(d)) / scale


def camera_shift(ref_gray, live_gray):
    """Whole-picture translation in pixels (phase correlation, Hann window)."""
    win = cv2.createHanningWindow(ref_gray.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(live_gray), win)
    return float(np.hypot(dx, dy)), float(resp)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    node, label, rot = resolve(sys.argv[1])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *source_args(node, label),
           "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=0, preexec_fn=die_with_parent)
    st = {"frame": None, "alive": True}

    def reader():
        n = W * H * 3
        while st["alive"]:
            buf = b""
            while len(buf) < n:
                chunk = proc.stdout.read(n - len(buf))
                if not chunk:
                    st["alive"] = False
                    return
                buf += chunk
            f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            st["frame"] = cv2.rotate(f, CV_ROT[rot]) if rot in CV_ROT else f
    threading.Thread(target=reader, daemon=True).start()

    base = vision.PoseLandmarkerOptions(base_options=mp_tasks.BaseOptions(model_asset_path=MODEL),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=1)
    pose_img = vision.PoseLandmarker.create_from_options(base)

    def detect(img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return pose_img.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))

    ref, ref_pts, ref_gray, ref_edges, ref_light = None, None, None, None, None

    def set_reference(img):
        nonlocal ref, ref_pts, ref_gray, ref_edges, ref_light
        ref = img.copy()
        ref_pts = pose_points(detect(ref), ref.shape[1], ref.shape[0])
        ref_gray = cv2.cvtColor(cv2.resize(ref, (ref.shape[1] // 2, ref.shape[0] // 2)), cv2.COLOR_BGR2GRAY)
        ref_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 140)
        ref_light = float(ref_gray.mean())

    # wait for the first frame so a file reference can be matched to the live size
    t0 = time.time()
    while st["frame"] is None and st["alive"] and time.time() - t0 < 15:
        time.sleep(0.05)
    if st["frame"] is None:
        sys.exit("no video from camera")
    if len(sys.argv) > 2:
        r = load_reference(sys.argv[2])
        set_reference(cv2.resize(r, (st["frame"].shape[1], st["frame"].shape[0])))

    win = f"cam-ghost {label}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    click = {"key": None}
    buttons = []

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            for x0, x1, y0, key in buttons:
                if x0 <= x <= x1 and y >= y0:
                    click["key"] = key
    cv2.setMouseCallback(win, on_mouse)

    mode, alpha, show_pose, note, note_t = "blend", 0.5, True, "", 0.0
    live_pts, shift, light, pmatch, k = None, None, None, None, 0
    while st["alive"]:
        live = st["frame"].copy()
        h, w = live.shape[:2]
        k += 1
        if ref is not None and k % 3 == 0:  # checks at ~10 Hz
            live_pts = pose_points(detect(live), w, h)
            lg = cv2.cvtColor(cv2.resize(live, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
            shift = camera_shift(ref_gray, lg)
            light = 100.0 * (float(lg.mean()) - ref_light) / max(ref_light, 1.0)
            pmatch = pose_distance(ref_pts, live_pts)

        img = live
        if ref is not None and mode == "blend":
            img = cv2.addWeighted(live, 1 - alpha, ref, alpha, 0)
        elif ref is not None and mode == "outline":
            img = live.copy()
            img[ref_edges > 0] = MAGENTA
        elif ref is not None and mode == "difference":
            d = cv2.absdiff(live, ref)
            img = cv2.applyColorMap(cv2.convertScaleAbs(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY), alpha=2.0), cv2.COLORMAP_INFERNO)
        if ref is not None and show_pose:
            draw_pose(img, ref_pts, MAGENTA)
            draw_pose(img, live_pts, GREEN)

        s = 860 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        dh, dw = img.shape[:2]
        put(img, f"{label}  ghost: {mode if ref is not None else 'no reference (press c)'}", (10, 28), WHITE, 0.65, 2)
        y = 58
        if ref is not None:
            if shift:
                px = shift[0] * 2  # measured at half size
                c = GREEN if px < 3 else YELLOW if px < 8 else RED
                put(img, f"camera shift {px:4.1f} px  {'OK' if px < 3 else 'MOVED'}", (10, y), c, 0.6, 2)
                y += 28
            if pmatch is not None:
                c = GREEN if pmatch < 4 else YELLOW if pmatch < 8 else RED
                put(img, f"pose match {pmatch:4.1f}% off  {'matched' if pmatch < 4 else 'adjust pose'}", (10, y), c, 0.6, 2)
            else:
                put(img, "pose match: need the whole body in both", (10, y), (170, 170, 170), 0.55)
            y += 28
            if light is not None:
                c = GREEN if abs(light) < 5 else YELLOW if abs(light) < 12 else RED
                put(img, f"light {light:+5.1f}%", (10, y), c, 0.6, 2)
        if note and time.time() - note_t < 3:
            put(img, note, (10, dh - 14), GREEN, 0.6, 2)

        bar = np.full((44, dw, 3), 40, np.uint8)
        buttons.clear()
        items = [("capture ref (c)", "c"), (f"mode: {mode} (m)", "m"), ("opacity - ([)", "["), ("opacity + (])", "]"),
                 ("pose (p)", "p")]
        bw = dw // len(items)
        for i, (t, key) in enumerate(items):
            x0 = i * bw
            cv2.rectangle(bar, (x0 + 3, 4), (x0 + bw - 3, 40), (80, 80, 80), -1)
            cv2.putText(bar, t, (x0 + 8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
            buttons.append((x0, x0 + bw, dh, key))
        cv2.imshow(win, np.vstack([img, bar]))

        key = cv2.waitKey(30) & 0xFF
        ch = chr(key) if key < 128 else ""
        if click["key"]:
            ch, click["key"] = click["key"], None
        if ch == "q" or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if ch == "c":
            os.makedirs(REFDIR, exist_ok=True)
            path = os.path.join(REFDIR, f"{label}_{datetime.now():%Y%m%d_%H%M%S}.png")
            cv2.imwrite(path, live)
            set_reference(live)
            note, note_t = f"reference saved: {os.path.basename(path)}", time.time()
        elif ch == "m":
            mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
        elif ch == "[":
            alpha = max(0.1, alpha - 0.1)
        elif ch == "]":
            alpha = min(0.9, alpha + 0.1)
        elif ch == "p":
            show_pose = not show_pose
    st["alive"] = False
    proc.kill()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
