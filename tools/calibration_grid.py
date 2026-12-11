"""Calibration helper: render a grid of 9:16 views for several world-pitch corrections (pitch0).

Pick the pitch0 where light poles and doors are vertical and yaw 0 / pitch -5 looks at the court
(not the ceiling), then save it in camera.json. Run it again for every new camera mount.
Usage: python tools/calibration_grid.py VIDEO.insv OUT.jpg --t 600 --pitch0 -80,-75,-70
       [--views "(-45,-10,110),(0,-3,130),(45,-10,110)"]
"""
import argparse, ast, os, subprocess, sys, tempfile
import numpy as np, cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "padel360"))
import fisheye as F

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--t", type=float, default=600, help="second of the video to use")
ap.add_argument("--pitch0", default="-80,-75,-70")
ap.add_argument("--views", default="(-45,-10,110),(0,-3,130),(0,-15,100),(45,-10,110)")
a = ap.parse_args()

tmp = tempfile.mkdtemp()
frames = {}
for stream, name in ((1, "front"), (0, "back")):
    p = os.path.join(tmp, f"{name}.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.t), "-i", a.video, "-map", f"0:{stream}",
                    "-frames:v", "1", p], check=True)
    frames[name] = cv2.imread(p)
views = ast.literal_eval("[" + a.views + "]")
rows = []
for p0 in [float(v) for v in a.pitch0.split(",")]:
    F.PITCH0_DEG = p0
    row = []
    for yaw, pit, hf in views:
        im = F.render(frames["front"], frames["back"], F.make_maps(270, 480, yaw, pit, hf, "stereo"))
        cv2.putText(im, f"p0 {p0:g} y{yaw} p{pit} f{hf}", (5, 20), 0, 0.5, (0, 255, 255), 2)
        row.append(im)
    rows.append(np.hstack(row))
cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("saved", a.out)
