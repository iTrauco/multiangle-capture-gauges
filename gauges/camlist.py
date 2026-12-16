"""Camera discovery shared by the gauges.

With the optional `tailair-lock` helper (built from extras/obsbot-lock against the OBSBOT SDK) the gauges list
cameras by serial and can lock their settings. Without it they fall back to `v4l2-ctl --list-devices`: every
camera is listed under its /dev/video node, and settings are left as they are.

Each line has the helper's format: SERIAL <tab> NODE <tab> NAME <tab> MODEL.
"""

import os
import subprocess


def _v4l2_lines():
    try:
        out = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return ""
    lines, name = [], None
    for raw in out.splitlines():
        if raw and not raw.startswith(("\t", " ")):
            name = raw.split(" (")[0].split(":")[0].strip()
            continue
        node = raw.strip()
        if name and node.startswith("/dev/video"):
            if "virtual" in name.lower():
                name = None
                continue
            model = "tailair" if "tail air" in name.lower() else "tiny2" if "tiny" in name.lower() else "camera"
            lines.append(f"{os.path.basename(node)}\t{node}\t{name}\t{model}")
            name = None  # the first node of a device is its picture
    return "\n".join(lines)


def run_lock(lock, *args):
    """The helper's output for ARGS, or the v4l2 fallback for --list (and nothing for the rest)."""
    if os.access(lock, os.X_OK):
        return subprocess.run([lock, *args], capture_output=True, text=True).stdout
    return _v4l2_lines() if args == ("--list",) else ""
