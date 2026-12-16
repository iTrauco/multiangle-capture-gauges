# Multi-angle capture gauges

Small, standalone tools built to **gauge** a multi-angle video capture project while doing it: live readouts
that show whether each camera, take and pose matches what the task asks for, before anything is submitted.

They are a simple example of how purpose-built tooling can act as a gauge when completing a complex task:
instead of judging angles, framing and repeat poses by eye, each requirement gets a number or an overlay
you can check in real time.

The rig this was built on records **up to 8 PTZ camera angles simultaneously**. The gauges here were used with
three to four OBSBOT cameras (Tail Air, Tiny 2) on Linux; any UVC camera works.

## The task, in short

One performance is filmed from several cameras at once, and every clip has to line up with a written spec:

- **Camera angle (azimuth).** Camera 1 is the reference, in front of the person (0°). Every other camera's
  position is stated as an offset around the person: 45°, 90°, 135° to the right or left, or 180° behind.
  Cameras must be at least 45° apart.
- **Simultaneous recording.** All angles of a take start and stop together, so the clips line up frame for frame.
- **Matching takes.** When the same action is filmed twice (for example, before and after a small change), the
  starting pose, framing, camera position and light must match between takes.
- **Fixed format.** 1080p, 30 fps constant, in the orientation the spec asks for (landscape or portrait).

## The gauges

| Tool | Gauges | |
|---|---|---|
| `cam-azimuth.py` | Each camera's **azimuth in real time**, from 3D body pose; a top-down diagram; the 45° separation check; a floor mark to return to | `r` records **all cameras at once** |
| `cam-ghost.py` | A **live outline** (or blend / difference) of a reference frame over the camera, with camera shift, pose match and light change readouts | `c` captures the reference, `m` cycles the overlay |
| `camdesk.py` | Every camera in one window with grid, centre cross and an automatic **leveler** | `r` records all, `g` grid, `l` leveler |
| `azimuth_check.py` | Azimuth of every camera **after** a take, from the recordings (lined up on the clap) | prints the offset per clip |

## Setup

Linux with `ffmpeg`, `v4l-utils` and conda:

```bash
./setup.sh                      # conda env "multiangle-gauges" + pose model
conda activate multiangle-gauges
v4l2-ctl --list-devices         # find each camera's /dev/videoN
```

Optional: `gauges/cameras.example.conf` → `gauges/cameras.conf` names the cameras and how each picture is turned
upright. `extras/obsbot-lock/` is a helper that lists OBSBOT cameras by serial and locks their settings; it
needs the OBSBOT SDK, which is not included. Without it every camera is found by its `/dev/video` node.

## Run

```bash
cd gauges

# Live azimuth on three cameras: NODE:ROTATE:NAME, the first one is camera 1
python cam-azimuth.py /dev/video4:none:front /dev/video6:cw:right /dev/video9:none:left

# Outline of a reference pose over one camera (reference optional: image, or video@seconds)
python cam-ghost.py /dev/video4 take1.mp4@1.5

# All cameras in one window, grid and record-all
python camdesk.py

# Azimuth from a finished take
python azimuth_check.py takes/set_*.mp4 --cam1 front
```

Recordings go to `gauges/takes/` and `gauges/recordings/` (H.264 High, 1080p, 30 fps constant).

## Demo

`demo/` holds a short recording of the gauges in use: simultaneous recording, live azimuth and the outline guide.
