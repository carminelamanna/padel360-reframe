"""Render the candidate clips for review: landscape 1280x720, fixed view of the whole court, numbered.

The editor watches them, deletes the ones they do not want, then the rest are renumbered (renumber.py).
Usage: python candidates.py MOMENTS.json OUT_DIR [--before 10 --after 6]
"""
import argparse, json, os, subprocess, sys
import numpy as np
from common import CAMERA, MATCH, WORKDIR, HERE

ap = argparse.ArgumentParser(); ap.add_argument("moments"); ap.add_argument("out")
ap.add_argument("--before", type=float, default=10); ap.add_argument("--after", type=float, default=6)
a = ap.parse_args()
VIEW = CAMERA.get("candidate_view", [0, -12, 180])     # yaw, pitch, hfov of the fixed review view
os.makedirs(a.out, exist_ok=True)
C = json.load(open(a.moments))
lines = []
for i, c in enumerate(C, 1):
    t0 = max(0, c["t"] - c.get("before", a.before)); t1 = c["t"] + c.get("after", a.after)
    minute = (c["file"] - 1) * MATCH["minutes_per_file"] + c["t"] / 60
    reason = "_".join(m.split()[0] for m in c["reasons"][:3]).replace("(", "")
    name = f"{i:02d}_min{int(minute):02d}_{reason}.mp4"
    csv = WORKDIR / f"candidate_{i:02d}.csv"
    with open(csv, "w") as fo:
        fo.write("t,yaw,pitch,hfov\n")
        for tt in np.arange(t0, t1, 1 / 25):
            fo.write(f"{tt:.3f},{VIEW[0]},{VIEW[1]},{VIEW[2]}\n")
    subprocess.run([sys.executable, str(HERE / "render.py"), f"{MATCH['source_dir']}/{c['video']}.insv", str(csv),
                    os.path.join(a.out, name), "--w", "1280", "--h", "720", "--bitrate", "8M"],
                   check=True, stderr=subprocess.DEVNULL)
    lines.append(f"{i:02d}. match minute {int(minute)}:{int((minute % 1) * 60):02d} - {', '.join(c['reasons'])}"
                 + (f' - "{c["text"]}"' if c["text"] else ""))
    print(name, flush=True)
open(os.path.join(a.out, "list.txt"), "w").write("\n".join(lines) + "\n")
