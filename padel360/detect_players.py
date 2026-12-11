"""Step 1: detect people (YOLO) on one fisheye lens and store their world position and shirt colours.

Usage: python detect_players.py VIDEO.insv OUT.jsonl [--start S] [--dur D] [--fps 10] [--lens front|back]
Each line: {"t": seconds, "det": [[cls, conf, yaw, pitch_feet, height_deg, white, black, red, teal, yellow, blue], ...]}
The colour values are the fraction of torso pixels of each colour (people only).
"""
import argparse, json, subprocess, sys, time
import numpy as np, cv2
from ultralytics import YOLO
import fisheye as F
from common import HWACCEL, device, model_path

# shirt colours (OpenCV HSV, H 0-180): fraction of the central part of the box in each colour
COLOURS = ["white", "black", "red", "teal", "yellow", "blue"]


def torso_colours(img, x1, y1, x2, y2):
    # in the raw 360 image people can be rotated: use the central part of the box
    w, h = x2 - x1, y2 - y1
    sl = img[int(y1 + 0.15 * h):int(y2 - 0.15 * h), int(x1 + 0.15 * w):int(x2 - 0.15 * w)]
    if sl.size == 0: return [0.0] * len(COLOURS)
    H, S, V = [c.astype(np.int16) for c in cv2.split(cv2.cvtColor(sl, cv2.COLOR_BGR2HSV))]
    court = (H >= 100) & (H <= 130) & (S > 90) & (V > 60)          # blue court background: excluded
    m = {"white": (S < 55) & (V > 150), "black": V < 65,
         "red": ((H < 10) | (H > 165)) & (S > 80) & (V > 60),
         "teal": (H >= 70) & (H < 100) & (S > 50) & (V > 60),
         "yellow": (H >= 20) & (H < 40) & (S > 80) & (V > 80), "blue": court}
    n = max(1, int((~court).sum()))
    return [round(float((m[k] & ~court).sum()) / n, 2) if k != "blue" else round(float(court.mean()), 2) for k in COLOURS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=0)
    ap.add_argument("--fps", type=float, default=10); ap.add_argument("--size", type=int, default=1920)
    ap.add_argument("--model", default=model_path("yolo11s.pt"))
    ap.add_argument("--lens", default="front", choices=["front", "back"])
    a = ap.parse_args()

    S = a.size; k = 3840 / S; dev = device()
    cmd = ["ffmpeg", "-v", "error", *HWACCEL, "-ss", str(a.start)] + (["-t", str(a.dur)] if a.dur else [])
    cmd += ["-i", a.video, "-map", "0:1" if a.lens == "front" else "0:0", "-vf", f"fps={a.fps},scale={S}:{S}",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=S * S * 3 * 2)
    m = YOLO(a.model)
    n = 0; t0 = time.time()
    with open(a.out, "w") as fo:
        while True:
            buf = p.stdout.read(S * S * 3)
            if len(buf) < S * S * 3: break
            img = np.frombuffer(buf, np.uint8).reshape(S, S, 3)
            r = m.predict(img, imgsz=S, classes=[0, 32], conf=0.15, device=dev, verbose=False)[0]
            det = []
            for b, c, cl in zip(r.boxes.xyxy.cpu().numpy() * k, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = b
                if F.lens_theta((x1 + x2) / 2, (y1 + y2) / 2, a.lens) > 95: continue   # the other lens sees it better
                # any orientation: feet = lowest point of the box in the world, head = highest
                xs = np.array([x1, (x1 + x2) / 2, x2, x1, x2, x1, (x1 + x2) / 2, x2, (x1 + x2) / 2])
                ys = np.array([y1, y1, y1, (y1 + y2) / 2, (y1 + y2) / 2, y2, y2, y2, (y1 + y2) / 2])
                yw, pw = F.pixel_to_world(xs, ys, lens=a.lens)
                yaw = yw[-1]
                pit, ptop = (pw.min(), pw.max()) if cl == 0 else (pw[-1], pw[-1])
                col = torso_colours(img, x1 / k, y1 / k, x2 / k, y2 / k) if cl == 0 else []
                det.append([int(cl), round(float(c), 3), round(float(yaw), 2), round(float(pit), 2),
                            round(float(ptop - pit), 2)] + col)
            fo.write(json.dumps({"t": round(a.start + n / a.fps, 3), "det": det}) + "\n")
            n += 1
            if n % 100 == 0:
                el = time.time() - t0
                print(f"{n} frames, {n / el:.1f} fps, t={a.start + n / a.fps:.0f}s", file=sys.stderr, flush=True)
    print(f"done: {n} frames in {time.time() - t0:.0f}s", file=sys.stderr)
