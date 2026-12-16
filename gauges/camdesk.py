#!/usr/bin/env python3
"""camdesk: one window for every OBSBOT camera (Tail Air, Tiny 2).

Left: a live tile per camera, each turned upright per cameras.conf.
Right: switches for every overlay (or none at all), recording, the SDK checklist,
and the selected camera's details and settings (click a tile to select it).

Start with --tall for a window half a display wide (controls below the cameras).

Keys (mirror the switches): Tab hide/show controls, 1-9 move the selected camera to that slot, r record/stop, h overlays on/off, g grid, c cross,
l leveler, i info, m monochrome, q quit.

Recordings: recordings/<time>_<label>_<serial>.mp4, H.264 High, 30 fps constant,
8-bit 4:2:0, Rec.709 SDR; portrait for cameras on their side, landscape upright.
Overlays are drawn on the preview only, unless "Burn guides into recording" is on.
"""
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime

import gi

# GTK 3 must be pinned before OpenCV is imported: OpenCV 5 pulls in GTK 4 otherwise.
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import GLib, Gdk, GdkPixbuf, Gtk  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from camlist import run_lock

HERE = os.path.dirname(os.path.realpath(__file__))
LOCK = os.path.join(HERE, "tailair-lock")
CONF = os.path.join(HERE, "cameras.conf")
RECDIR = os.path.join(HERE, "recordings")
LOGDIR = os.path.join(HERE, "logs")
PREVIEW_LONG = 640  # px, long side of the frames ffmpeg sends for preview
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, YELLOW, RED, WHITE, GREY = (80, 220, 80), (0, 220, 255), (60, 60, 255), (255, 255, 255), (170, 170, 170)
NVENC = "h264_nvenc" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
SIZES = {"1080p": ((1920, 1080), "12M"), "4K": ((3840, 2160), "45M")}
# name -> (columns or None for one row, cell aspect w:h or None for natural size)
LAYOUTS = {
    "Quadrants 2x2, wide window": (2, (16, 9)),
    "Quadrants 2x2, tall window": (2, (9, 16)),
    "One row": (None, None),
    "One column": (1, None),
}


def slot_name(i, quad):
    return f"Q{i + 1}" if quad and i < 4 else f"#{i + 1}"


def fit(img, cw, ch):
    """Scale img to fit inside a cw x ch cell, centred on dark grey (letterbox)."""
    h, w = img.shape[:2]
    k = min(cw / w, ch / h)
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    cell = np.full((ch, cw, 3), 28, np.uint8)
    x, y = (cw - nw) // 2, (ch - nh) // 2
    cell[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cell


# ---------------------------------------------------------------- config
def read_conf():
    conf = {}
    if os.path.exists(CONF):
        for line in open(CONF):
            p = line.split()
            if p and not p[0].startswith("#"):
                conf[p[0]] = {"rot": p[1] if len(p) > 1 else "cw", "label": p[2] if len(p) > 2 else None,
                              "rec": not (len(p) > 3 and p[3] == "norec")}
    return conf


def write_conf(cams):
    old = read_conf()
    conf = {c.sn: {"rot": c.rot, "label": c.label, "rec": c.include} for c in cams}  # current order first
    conf.update({sn: v for sn, v in old.items() if sn not in conf})  # cameras not plugged in now
    with open(CONF, "w") as f:
        f.write("# SERIAL          ROTATE  LABEL      [norec]     (line order = quadrant order Q1, Q2, ...)\n"
                "# ROTATE: cw|ccw = camera clamped on its side -> portrait; none = upright -> landscape\n")
        for sn, v in conf.items():
            label = re.sub(r"\s+", "_", v["label"] or sn)
            f.write(f"{sn:<17} {v['rot']:<7} {label}{'' if v['rec'] else '  norec'}\n")


def list_cameras():
    out = run_lock(LOCK, "--list")
    conf = read_conf()
    cams = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        sn, node, name, model = parts
        c = conf.get(sn, {})
        cams.append(Camera(sn, node, name, model, c.get("rot", "cw" if model == "tailair" else "none"),
                           c.get("label") or name, c.get("rec", True)))
    order = list(conf)
    cams.sort(key=lambda c: order.index(c.sn) if c.sn in order else len(order))
    return cams


# ---------------------------------------------------------------- one camera
class Camera:
    def __init__(self, sn, node, name, model, rot, label, include):
        self.sn, self.node, self.name, self.model = sn, node, name, model
        self.rot, self.label, self.include = rot, label, include
        self.frame = None
        self.frame_t = 0.0
        self.fps = 0.0
        self.proc = None
        self.recfile = None
        self.verify = None   # (ok, text) after a recording
        self.data = None     # JSON from tailair-lock: checks + details
        self.tilt = None
        self.lock = threading.Lock()
        self.alive = True
        self.widgets = {}

    @property
    def portrait(self):
        return self.rot in ("cw", "ccw")

    def preview_dims(self):
        s = PREVIEW_LONG
        return (s * 9 // 16, s) if self.portrait else (s, s * 9 // 16)

    def rec_dims(self, size):
        w, h = SIZES[size][0]
        return (h, w) if self.portrait else (w, h)

    def rot_filter(self):
        return {"cw": "transpose=1", "ccw": "transpose=2"}.get(self.rot, "null")

    def start(self, record_to=None, burn=False, size="1080p"):
        """(Re)start ffmpeg: raw preview frames on stdout, plus an H.264 file when record_to is set."""
        self.stop()
        (iw, ih), bitrate = SIZES[size] if record_to else SIZES["1080p"]
        pw, ph = self.preview_dims()
        inp = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
               "-video_size", f"{iw}x{ih}", "-framerate", "30", "-i", self.node]
        if record_to:
            rw, rh = self.rec_dims(size)
            t = max(2, rw // 540)
            guides = (f",drawgrid=w=iw/3:h=ih/3:t={t}:c=white@0.5,"
                      f"drawbox=x=iw/2-{t}:y=ih/2-{20*t}:w={2*t}:h={40*t}:c=red@0.8:t=fill,"
                      f"drawbox=x=iw/2-{20*t}:y=ih/2-{t}:w={40*t}:h={2*t}:c=red@0.8:t=fill") if burn else ""
            fc = (f"[0:v]{self.rot_filter()},scale={rw}:{rh},split=2[r0][v0];"
                  f"[r0]null{guides}[rec];[v0]scale={pw}:{ph}[view]")
            enc = (["-c:v", "h264_nvenc", "-preset", "p5", "-profile:v", "high", "-rc", "cbr", "-b:v", bitrate]
                   if NVENC else ["-c:v", "libx264", "-preset", "veryfast", "-profile:v", "high", "-crf", "18"])
            cmd = inp + ["-filter_complex", fc,
                         "-map", "[rec]", *enc, "-pix_fmt", "yuv420p", "-r", "30", "-fps_mode", "cfr", "-g", "60",
                         "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                         "-color_range", "tv", "-metadata", f"comment=camera {self.sn}",
                         "-movflags", "+frag_keyframe+empty_moov+default_base_moof", record_to,
                         "-map", "[view]", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        else:
            cmd = inp + ["-vf", f"{self.rot_filter()},scale={pw}:{ph}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        log = open(os.path.join(LOGDIR, f"{self.sn}.log"), "a")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
        self.recfile = record_to
        self.frame = None
        threading.Thread(target=self._reader, args=(self.proc, pw, ph), daemon=True).start()

    def stop(self):
        p, self.proc = self.proc, None
        if not p:
            return
        try:  # 'q' makes ffmpeg finish the file properly
            p.stdin.write(b"q")
            p.stdin.flush()
        except OSError:
            pass
        try:
            p.wait(timeout=6)
        except subprocess.TimeoutExpired:
            p.kill()

    def _reader(self, proc, pw, ph):
        n = pw * ph * 3
        t0, count, k = time.time(), 0, 0
        while self.alive and proc.poll() is None:
            buf = b""
            while len(buf) < n:
                chunk = proc.stdout.read(n - len(buf))
                if not chunk:
                    return
                buf += chunk
            img = np.frombuffer(buf, np.uint8).reshape(ph, pw, 3)
            count += 1
            k += 1
            if time.time() - t0 >= 1.0:
                self.fps, t0, count = count / (time.time() - t0), time.time(), 0
            if k % 6 == 0:
                try:
                    self.tilt = estimate_tilt(img)
                except Exception:  # the leveler must never stop the video
                    self.tilt = None
            with self.lock:
                self.frame, self.frame_t = img, time.time()


# ---------------------------------------------------------------- leveler
def estimate_tilt(img):
    """Tilt in degrees, read from the picture: weighted median deviation of long
    near-vertical and near-horizontal lines. None when too few lines."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 60, minLineLength=min(img.shape[:2]) // 5, maxLineGap=6)
    if lines is None:
        return None
    devs, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90  # -90..90, 0 = horizontal
        if abs(a) <= 15:
            d = a
        elif abs(abs(a) - 90) <= 15:
            d = a - 90 if a > 0 else a + 90
        else:
            continue
        devs.append(d)
        weights.append(np.hypot(x2 - x1, y2 - y1))
    if len(devs) < 3:
        return None
    order = np.argsort(devs)
    cw = np.cumsum(np.array(weights)[order])
    return float(np.array(devs)[order][np.searchsorted(cw, cw[-1] / 2)])


# ---------------------------------------------------------------- drawing
def put(img, s, org, color, scale=0.5, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def render(cam, ov, recording, rec_t0):
    with cam.lock:
        img = cam.frame.copy() if cam.frame is not None else None
        stale = time.time() - cam.frame_t > 3
    pw, ph = cam.preview_dims()
    if img is None:
        img = np.full((ph, pw, 3), 20, np.uint8)
        put(img, "no video", (20, ph // 2), GREY, 0.7)
    elif stale:
        put(img, "video stalled", (20, ph // 2), RED, 0.7, 2)
    h, w = img.shape[:2]
    col = (lambda c: WHITE) if ov["mono"] else (lambda c: c)
    if ov["on"]:
        if ov["grid"]:
            for k in (1, 2):
                cv2.line(img, (w * k // 3, 0), (w * k // 3, h), WHITE, 1, cv2.LINE_AA)
                cv2.line(img, (0, h * k // 3), (w, h * k // 3), WHITE, 1, cv2.LINE_AA)
        if ov["cross"]:
            cv2.line(img, (w // 2 - 25, h // 2), (w // 2 + 25, h // 2), col(RED), 2)
            cv2.line(img, (w // 2, h // 2 - 25), (w // 2, h // 2 + 25), col(RED), 2)
        if ov["level"]:
            t = cam.tilt
            cx, cy, L = w // 2, h // 2, int(min(w, h) * 0.45)
            cv2.line(img, (cx - L, cy), (cx + L, cy), GREY, 1, cv2.LINE_AA)
            if t is None:
                put(img, "level: no straight lines in view", (10, h - 36), GREY, 0.45)
            else:
                c = col(GREEN if abs(t) < 1 else YELLOW if abs(t) < 3 else RED)
                r = np.radians(t)
                dx, dy = int(L * np.cos(r)), int(L * np.sin(r))
                cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), c, 2, cv2.LINE_AA)
                hint = "level" if abs(t) < 1 else ("rotate clockwise" if t < 0 else "rotate counter-clockwise")
                put(img, f"tilt {t:+.1f} deg  {hint}", (10, h - 36), c, 0.5, 1)
        if ov["name"]:
            put(img, cam.label, (10, 24), WHITE, 0.6, 2)
        if ov["badge"] and cam.data is not None:
            bad = [x for x in cam.data["checks"] if x["ok"] == 0]
            s = "checklist ok" if not bad else f"{len(bad)} check(s) FAIL"
            put(img, s, (10, 46), col(GREEN if not bad else RED), 0.45, 1)
        if ov["info"]:
            fc = col(GREEN if 29 <= cam.fps <= 31 else YELLOW)
            put(img, f"{'portrait ' + cam.rot if cam.portrait else 'landscape'} | {cam.fps:4.1f} fps"
                     f"{'' if cam.include else ' | NOT RECORDING'}", (10, h - 12), fc, 0.45)
            if cam.verify:
                ok, _ = cam.verify
                put(img, "last file OK" if ok else "last file FAIL", (w - 120, h - 12), col(GREEN if ok else RED), 0.45)
    if recording and cam.include:  # always shown: it is status, not an overlay
        cv2.circle(img, (w - 18, 18), 8, RED, -1)
        s = int(time.time() - rec_t0)
        put(img, f"{s // 60:02d}:{s % 60:02d}", (w - 80, 24), RED, 0.5, 1)
    return img


def verify_file(cam, path, size):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,width,height,avg_frame_rate,pix_fmt,color_transfer:format=duration",
                        "-of", "default=nw=1", path], capture_output=True, text=True).stdout
    kv = dict(l.split("=", 1) for l in r.splitlines() if "=" in l)
    rw, rh = cam.rec_dims(size)
    ok = (kv.get("codec_name") == "h264" and kv.get("profile") == "High" and kv.get("width") == str(rw)
          and kv.get("height") == str(rh) and kv.get("avg_frame_rate") == "30/1" and kv.get("pix_fmt") == "yuv420p"
          and kv.get("color_transfer") in ("bt709", None))
    try:
        dur = float(kv.get("duration", "0"))
    except ValueError:
        dur = 0.0
    cam.verify = (ok, f"{kv.get('codec_name')} {kv.get('profile')} {kv.get('width')}x{kv.get('height')} "
                      f"{kv.get('avg_frame_rate')} fps, {kv.get('color_transfer')}, {dur:.1f}s\n{os.path.basename(path)}")


# ---------------------------------------------------------------- window
CSS = b"""
.tile { border: 3px solid #333; background: #111; }
.tile.selected { border: 3px solid #4aa3ff; }
.rec-on { background: #c62828; color: white; font-weight: bold; }
"""


class App(Gtk.Window):
    def __init__(self):
        super().__init__(title="camdesk")
        self.set_default_size(1900, 1000)
        css = Gtk.CssProvider()
        css.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.ov = dict(on=True, grid=True, cross=True, level=True, name=True, badge=True, info=True, mono=False)
        self.cams, self.selected = [], None
        self.recording, self.rec_t0, self.rec_size = False, 0.0, "1080p"
        self.busy = False

        root = Gtk.Paned()
        self.root = root
        self.add(root)
        self.grid = Gtk.Grid(row_spacing=6, column_spacing=6, halign=Gtk.Align.CENTER, valign=Gtk.Align.START)
        sc = Gtk.ScrolledWindow()
        sc.add(self.grid)
        self.view_area = sc
        root.pack1(sc, True, False)
        self.side = self.build_sidebar()
        root.pack2(self.side, False, False)
        root.set_position(1500)

        self.connect("key-press-event", self.on_key)
        self.connect("delete-event", self.on_quit)
        self.rescan()
        GLib.timeout_add(50, self.tick)

    # ---------- sidebar
    def section(self, box, title):
        lab = Gtk.Label(xalign=0)
        lab.set_markup(f"<b>{title}</b>")
        lab.set_margin_top(12)
        box.pack_start(lab, False, False, 0)

    def check(self, box, text, key, store):
        b = Gtk.CheckButton(label=text, active=store[key])
        b.connect("toggled", lambda w: store.__setitem__(key, w.get_active()))
        box.pack_start(b, False, False, 0)
        return b

    def build_sidebar(self):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.set_margin_start(10); box.set_margin_end(10); box.set_margin_top(6); box.set_margin_bottom(10)

        self.section(box, "Recording")
        self.rec_btn = Gtk.Button(label="● Record all")
        self.rec_btn.connect("clicked", lambda w: self.toggle_record())
        box.pack_start(self.rec_btn, False, False, 0)
        self.rec_lab = Gtk.Label(label="not recording", xalign=0)
        box.pack_start(self.rec_lab, False, False, 0)
        row = Gtk.Box(spacing=6)
        row.pack_start(Gtk.Label(label="Size"), False, False, 0)
        self.size = Gtk.ComboBoxText()
        for s in SIZES:
            self.size.append_text(s)
        self.size.set_active(0)
        row.pack_start(self.size, False, False, 0)
        box.pack_start(row, False, False, 0)
        self.burn = Gtk.CheckButton(label="Burn guides (grid + cross) into recording")
        box.pack_start(self.burn, False, False, 0)
        ob = Gtk.Button(label="Open recordings folder")
        ob.connect("clicked", lambda w: subprocess.Popen(["xdg-open", RECDIR]))
        box.pack_start(ob, False, False, 0)

        self.section(box, "Overlays (preview only)")
        self.ov_widgets = {}
        sw_row = Gtk.Box(spacing=6)
        self.ov_switch = Gtk.Switch(active=True)
        self.ov_switch.connect("notify::active", lambda w, p: self.ov.__setitem__("on", w.get_active()))
        sw_row.pack_start(self.ov_switch, False, False, 0)
        sw_row.pack_start(Gtk.Label(label="Show overlays  (h)"), False, False, 0)
        box.pack_start(sw_row, False, False, 0)
        for key, text in [("grid", "Grid, thirds  (g)"), ("cross", "Centre cross  (c)"), ("level", "Leveler  (l)"),
                          ("name", "Camera name"), ("badge", "Checklist badge"), ("info", "Info line, fps  (i)"),
                          ("mono", "Monochrome, no colours  (m)")]:
            self.ov_widgets[key] = self.check(box, text, key, self.ov)
        self.section(box, "Window shape")
        self.shape = Gtk.ComboBoxText()
        for t in ("Wide: controls on the right", "Tall, half a display: controls below"):
            self.shape.append_text(t)
        self.shape.set_active(0)
        self.shape.connect("changed", lambda w: self.set_shape(w.get_active() == 1))
        box.pack_start(self.shape, False, False, 0)
        box.pack_start(Gtk.Label(label="Tab hides / shows these controls.", xalign=0), False, False, 0)

        self.section(box, "Layout")
        self.layout = Gtk.ComboBoxText()
        for name in LAYOUTS:
            self.layout.append_text(name)
        self.layout.set_active(0)
        self.layout.connect("changed", lambda w: self.build_grid())
        box.pack_start(self.layout, False, False, 0)
        box.pack_start(Gtk.Label(label="Move a camera: select its tile, then press 1-9\nor pick its slot below.", xalign=0), False, False, 0)
        row = Gtk.Box(spacing=6)
        row.pack_start(Gtk.Label(label="Tile size"), False, False, 0)
        self.tile_size = Gtk.ComboBoxText()
        for s in ("small", "medium", "large"):
            self.tile_size.append_text(s)
        self.tile_size.set_active(0)  # small: 5+ cameras fit one row
        row.pack_start(self.tile_size, False, False, 0)
        box.pack_start(row, False, False, 0)

        self.section(box, "Cameras")
        for text, fn in [("Lock all to checklist + check", lambda w: self.refresh(True)),
                         ("Re-check (read only)", lambda w: self.refresh(False)),
                         ("Rescan cameras (after plugging in)", lambda w: self.rescan())]:
            b = Gtk.Button(label=text)
            b.connect("clicked", fn)
            box.pack_start(b, False, False, 0)
        self.status = Gtk.Label(label="", xalign=0, wrap=True)
        box.pack_start(self.status, False, False, 0)

        self.section(box, "Selected camera  (click a tile)")
        self.sel_title = Gtk.Label(label="none", xalign=0, selectable=True, wrap=True)
        box.pack_start(self.sel_title, False, False, 0)
        g = Gtk.Grid(column_spacing=6, row_spacing=4)
        g.attach(Gtk.Label(label="Label", xalign=0), 0, 0, 1, 1)
        self.sel_label = Gtk.Entry()
        self.sel_label.connect("activate", lambda w: self.apply_selected())
        g.attach(self.sel_label, 1, 0, 1, 1)
        g.attach(Gtk.Label(label="Mount", xalign=0), 0, 1, 1, 1)
        self.sel_rot = Gtk.ComboBoxText()
        for k, t in [("cw", "on its side → portrait (cw)"), ("ccw", "on its side → portrait (ccw)"),
                     ("none", "upright → landscape")]:
            self.sel_rot.append(k, t)
        g.attach(self.sel_rot, 1, 1, 1, 1)
        self.sel_inc = Gtk.CheckButton(label="Record this camera")
        g.attach(self.sel_inc, 1, 2, 1, 1)
        ab = Gtk.Button(label="Apply")
        ab.connect("clicked", lambda w: self.apply_selected())
        g.attach(ab, 1, 3, 1, 1)
        g.attach(Gtk.Label(label="Slot", xalign=0), 0, 4, 1, 1)
        self.sel_slot = Gtk.ComboBoxText()
        self.sel_slot_lock = False
        self.sel_slot.connect("changed", lambda w: None if self.sel_slot_lock else self.move_to(w.get_active()))
        g.attach(self.sel_slot, 1, 4, 1, 1)
        box.pack_start(g, False, False, 0)
        self.sel_checks = Gtk.Label(xalign=0, selectable=True, wrap=True)
        box.pack_start(self.sel_checks, False, False, 0)
        self.sel_details = Gtk.Label(xalign=0, selectable=True, wrap=True)
        box.pack_start(self.sel_details, False, False, 0)
        self.sel_file = Gtk.Label(xalign=0, selectable=True, wrap=True)
        box.pack_start(self.sel_file, False, False, 0)

        sc = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
        sc.set_size_request(380, -1)
        sc.add(box)
        return sc

    # ---------- cameras
    def rescan(self):
        if self.recording:
            self.set_status("stop recording before rescanning")
            return
        self.set_status("looking for cameras…")
        for c in self.cams:
            c.alive = False
            c.stop()
        for ch in self.grid.get_children():
            self.grid.remove(ch)
        self.cams, self.selected = [], None

        def work():
            cams = list_cameras()
            GLib.idle_add(self.on_cams, cams)
        threading.Thread(target=work, daemon=True).start()

    def on_cams(self, cams):
        self.cams = cams
        for c in cams:
            ev = Gtk.EventBox()
            frame = Gtk.Frame()
            frame.get_style_context().add_class("tile")
            img = Gtk.Image()
            frame.add(img)
            ev.add(frame)
            ev.connect("button-press-event", lambda w, e, cam=c: self.select(cam))
            c.widgets = {"frame": frame, "img": img, "box": ev}
            c.start()
        self.build_grid()
        n_tail = sum(c.model == "tailair" for c in cams)
        self.set_status(f"{len(cams)} camera(s): {n_tail} Tail Air, {len(cams) - n_tail} Tiny. Checking…")
        if cams:
            self.select(cams[0])
        self.refresh(False)

    def refresh(self, write):
        if self.busy:
            return
        self.busy = True
        self.set_status("locking cameras…" if write else "reading cameras…")

        def work():
            out = run_lock(LOCK, "--lock-json" if write else "--json")
            data = {}
            for line in out.splitlines():
                try:
                    d = json.loads(line)
                    data[d["sn"]] = d
                except (ValueError, KeyError):
                    pass
            GLib.idle_add(self.on_data, data)
        threading.Thread(target=work, daemon=True).start()

    def on_data(self, data):
        self.busy = False
        for c in self.cams:
            c.data = data.get(c.sn)
        bad = [c.label for c in self.cams if c.data and not c.data["pass"]]
        missing = [c.label for c in self.cams if not c.data]
        s = "checklist: all cameras pass" if not bad else f"checklist FAIL: {', '.join(bad)}"
        if missing:
            s += f"\nno answer: {', '.join(missing)}"
        self.set_status(s)
        self.show_selected()

    def set_status(self, s):
        self.status.set_text(s)

    def set_shape(self, tall):
        """Tall: cameras on top, controls below, window half a display wide and full height."""
        mon = Gdk.Display.get_default().get_monitor_at_window(self.get_window()) if self.get_window() else None
        area = mon.get_workarea() if mon else None
        self.root.set_orientation(Gtk.Orientation.VERTICAL if tall else Gtk.Orientation.HORIZONTAL)
        if tall:
            if area:
                self.unmaximize()
                self.resize(area.width // 2, area.height)
                self.move(area.x, area.y)
                self.root.set_position(int(area.height * 0.62))
            self.side.set_size_request(-1, 200)
            if self.layout.get_active() == 0:
                self.layout.set_active(1)  # quadrants shaped for a tall window
        else:
            if area:
                self.resize(int(area.width * 0.9), int(area.height * 0.9))
                self.root.set_position(int(area.width * 0.9) - 400)
            self.side.set_size_request(380, -1)
            if self.layout.get_active() == 1:
                self.layout.set_active(0)

    def layout_spec(self):
        return LAYOUTS[self.layout.get_active_text() or next(iter(LAYOUTS))]

    def build_grid(self):
        """Place every camera's tile in its slot for the current layout."""
        for ch in self.grid.get_children():
            self.grid.remove(ch)
        cols, _ = self.layout_spec()
        cols = cols or max(1, len(self.cams))
        for i, c in enumerate(self.cams):
            self.grid.attach(c.widgets["box"], i % cols, i // cols, 1, 1)
        self.grid.show_all()
        if self.selected:
            self.select(self.selected)

    def move_to(self, slot):
        """Move the selected camera to slot (0-based), swapping with the camera there; saved to cameras.conf."""
        c = self.selected
        if c is None or slot is None or slot < 0 or slot >= len(self.cams):
            return
        i = self.cams.index(c)
        if i == slot:
            return
        self.cams[i], self.cams[slot] = self.cams[slot], self.cams[i]
        write_conf(self.cams)
        self.build_grid()
        quad = self.layout_spec()[1] is not None and self.layout_spec()[0] == 2
        self.set_status(f"{c.label} moved to {slot_name(slot, quad)}")

    def select(self, cam):
        self.selected = cam
        for c in self.cams:
            ctx = c.widgets["frame"].get_style_context()
            (ctx.add_class if c is cam else ctx.remove_class)("selected")
        self.sel_label.set_text(cam.label)
        self.sel_rot.set_active_id(cam.rot)
        self.sel_inc.set_active(cam.include)
        quad = self.layout_spec()[0] == 2
        self.sel_slot_lock = True
        self.sel_slot.remove_all()
        for i, other in enumerate(self.cams):
            self.sel_slot.append_text(f"{slot_name(i, quad)}  (now: {other.label})")
        self.sel_slot.set_active(self.cams.index(cam))
        self.sel_slot_lock = False
        self.show_selected()

    def show_selected(self):
        c = self.selected
        if not c:
            return
        d = c.data
        esc = GLib.markup_escape_text
        self.sel_title.set_markup(f"<b>{esc(c.label)}</b>  ({c.model})\nserial {c.sn}\n{c.node}"
                                  + (f"  ·  fw {esc(d['fw'])}" if d else ""))
        if not d:
            self.sel_checks.set_text("checklist: no data yet")
            self.sel_details.set_text("")
        else:
            lines = ["<b>Checklist</b>"]
            for x in d["checks"]:
                mark = {1: "<span foreground='#3c3'>PASS</span>", 0: "<span foreground='#f44'>FAIL</span>"}.get(x["ok"], "info")
                lines.append(f"{mark}  {esc(x['item'])}: {esc(x['got'])}")
            self.sel_checks.set_markup("\n".join(lines))
            det = ["<b>Details</b>"] + [f"{esc(k)}: <tt>{esc(v)}</tt>" for k, v in d["details"]]
            self.sel_details.set_markup("\n".join(det))
        if c.verify:
            ok, s = c.verify
            verdict = "<span foreground='#3c3'>OK</span>" if ok else "<span foreground='#f44'>FAIL</span>"
            self.sel_file.set_markup(f"<b>Last file</b> {verdict}\n{esc(s)}")
        else:
            self.sel_file.set_text("")

    def apply_selected(self):
        c = self.selected
        if not c:
            return
        if self.recording:
            self.set_status("stop recording before changing a camera")
            return
        rot = self.sel_rot.get_active_id() or c.rot
        changed_rot = rot != c.rot
        c.label = self.sel_label.get_text().strip() or c.name
        c.rot, c.include = rot, self.sel_inc.get_active()
        write_conf(self.cams)
        if changed_rot:
            c.start()
        self.set_status(f"saved {c.label} to cameras.conf")
        self.show_selected()

    # ---------- recording
    def toggle_record(self):
        if not self.recording:
            cams = [c for c in self.cams if c.include]
            if not cams:
                self.set_status("no camera is set to record")
                return
            self.rec_size = self.size.get_active_text()
            os.makedirs(RECDIR, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for c in cams:
                c.verify = None
                safe = re.sub(r"[^A-Za-z0-9_-]", "_", c.label)
                c.start(os.path.join(RECDIR, f"{stamp}_{safe}_{c.sn}.mp4"), self.burn.get_active(), self.rec_size)
            self.recording, self.rec_t0 = True, time.time()
            self.rec_btn.set_label("■ Stop recording")
            self.rec_btn.get_style_context().add_class("rec-on")
            self.size.set_sensitive(False)
            self.burn.set_sensitive(False)
        else:
            files = [(c, c.recfile) for c in self.cams if c.recfile]
            for c, _ in files:
                c.start()  # stops the recorder cleanly, back to preview only
            self.recording = False
            self.rec_btn.set_label("● Record all")
            self.rec_btn.get_style_context().remove_class("rec-on")
            self.size.set_sensitive(True)
            self.burn.set_sensitive(True)
            self.rec_lab.set_text(f"saved {len(files)} file(s), checking…")
            size = self.rec_size

            def work():
                for c, f in files:
                    verify_file(c, f, size)
                ok = sum(1 for c, _ in files if c.verify and c.verify[0])
                GLib.idle_add(self.rec_lab.set_text, f"last take: {ok}/{len(files)} files pass the check")
                GLib.idle_add(self.show_selected)
            threading.Thread(target=work, daemon=True).start()

    # ---------- loop
    def tick(self):
        scale = {"small": 0.6, "medium": 0.85, "large": 1.15}[self.tile_size.get_active_text() or "small"]
        cols, aspect = self.layout_spec()
        quad = cols == 2
        for i, c in enumerate(self.cams):
            img = render(c, self.ov, self.recording, self.rec_t0)
            h, w = img.shape[:2]
            if aspect:  # fixed quadrant cells filling the view, camera letterboxed inside
                rows = max(1, (len(self.cams) + cols - 1) // cols)
                aw = self.view_area.get_allocated_width() // cols - 12
                ah = self.view_area.get_allocated_height() // min(rows, 2) - 12
                k = min(aw / aspect[0], ah / aspect[1])
                cw, ch = max(64, int(aspect[0] * k)), max(64, int(aspect[1] * k))
                img = fit(img, cw, ch)
            else:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if self.ov["on"] and self.ov["name"]:
                put(img, slot_name(i, quad), (img.shape[1] - 46, img.shape[0] - 10), WHITE, 0.6, 2)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            pb = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(rgb.tobytes()), GdkPixbuf.Colorspace.RGB,
                                                 False, 8, w, h, w * 3)
            c.widgets["img"].set_from_pixbuf(pb)
        if self.recording:
            s = int(time.time() - self.rec_t0)
            n = sum(c.include for c in self.cams)
            self.rec_lab.set_text(f"RECORDING {n} camera(s)  {s // 60:02d}:{s % 60:02d}  ({self.rec_size})")
        return True

    def on_key(self, w, e):
        if isinstance(self.get_focus(), Gtk.Entry):
            return False
        k = Gdk.keyval_name(e.keyval)
        if k in ("Tab", "ISO_Left_Tab"):
            self.side.set_visible(not self.side.get_visible())
            return True
        if k == "r":
            self.toggle_record()
        elif k == "h":
            self.ov_switch.set_active(not self.ov_switch.get_active())
        elif k in ("g", "c", "l", "i", "m"):
            key = {"g": "grid", "c": "cross", "l": "level", "i": "info", "m": "mono"}[k]
            self.ov_widgets[key].set_active(not self.ov_widgets[key].get_active())
        elif k == "q":
            self.on_quit()
        elif k and k.isdigit() and k != "0":
            self.move_to(int(k) - 1)
        return True

    def on_quit(self, *a):
        for c in self.cams:
            c.alive = False
            c.stop()
        Gtk.main_quit()
        return False


def main():
    os.makedirs(RECDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    import sys
    win = App()
    win.show_all()
    if "--tall" in sys.argv:  # start in the half-display shape
        GLib.timeout_add(300, lambda: win.shape.set_active(1) or False)
    Gtk.main()


if __name__ == "__main__":
    main()
