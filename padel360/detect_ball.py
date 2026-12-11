"""Ball detector: bright yellow moving blobs, confirmed by a small trained CNN (ball_net.py).

Usage: python detect_ball.py VIDEO.insv MODEL.pt OUT.jsonl --start S --dur D [--lens front|back]
Each line: {"t": s, "balls": [[yaw, pitch, prob, cx, cy], ...]}  (only prob > 0.3)
"""
import argparse, json, subprocess, sys, time
import numpy as np, cv2, torch
import fisheye as F
from ball_net import Net
from common import HWACCEL, device

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=0)
ap.add_argument("--fps", type=float, default=25)
ap.add_argument("--lens", default="front", choices=["front", "back"])
a = ap.parse_args()
S = 1920; k = 3840 / S; P = 24; dev = device()

gy, gx = np.mgrid[0:S, 0:S].astype(np.float32) * k
YAW, PIT = [v.astype(np.float32) for v in F.pixel_to_world(gx, gy, lens=a.lens)]
area = ((np.abs(YAW) < 115) & (PIT > -80) & (PIT < 35) & (F.lens_theta(gx, gy, a.lens) <= 95)).astype(np.uint8)
net = Net().to(dev); net.load_state_dict(torch.load(a.model, map_location=dev)); net.eval()

cmd = ["ffmpeg", "-v", "error", *HWACCEL, "-ss", str(a.start)] + (["-t", str(a.dur)] if a.dur else []) + \
      ["-i", a.video, "-map", "0:1" if a.lens == "front" else "0:0", "-vf", f"fps={a.fps},scale={S}:{S}",
       "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=S * S * 3 * 2)
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
buf3 = []; n = 0; t0 = time.time()
fo = open(a.out, "w")
while True:
    b = p.stdout.read(S * S * 3)
    if len(b) < S * S * 3: break
    img = np.frombuffer(b, np.uint8).reshape(S, S, 3)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (24, 100, 160), (42, 255, 255))   # bright fluo yellow (the turf is darker)
    buf3.append((img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), yel))
    if len(buf3) == 3:
        (_, g0, _), (im1, g1, y1), (_, g2, _) = buf3
        d = cv2.min(cv2.absdiff(g1, g0), cv2.absdiff(g1, g2))
        mov = cv2.dilate((d > 15).astype(np.uint8), ker)
        cand = cv2.morphologyEx(((y1 > 0) & (mov > 0) & (area > 0)).astype(np.uint8), cv2.MORPH_CLOSE, ker)
        nl, lab, st, cen = cv2.connectedComponentsWithStats(cand)
        pts, X = [], []
        for j in range(1, nl):
            if not (2 <= st[j, cv2.CC_STAT_AREA] <= 500): continue
            cx, cy = int(cen[j][0]), int(cen[j][1])
            if cx < P or cy < P or cx >= S - P or cy >= S - P: continue
            sl = np.s_[cy - P:cy + P, cx - P:cx + P]
            X.append(np.concatenate([np.stack([g0[sl], g1[sl], g2[sl]], -1), im1[sl]], -1)); pts.append((cx, cy))
        out = []
        if X:
            with torch.no_grad():
                pr = torch.sigmoid(net(torch.from_numpy(np.array(X)).permute(0, 3, 1, 2).float().div(255).to(dev))).cpu().numpy()
            for (cx, cy), q in zip(pts, pr):
                if q > 0.3:
                    out.append([round(float(YAW[cy, cx]), 2), round(float(PIT[cy, cx]), 2), round(float(q), 3), cx, cy])
        fo.write(json.dumps({"t": round(a.start + (n - 1) / a.fps, 3), "balls": out}) + "\n")
        buf3.pop(0)
    n += 1
    if n % 500 == 0:
        print(f"{n} frames, {n / (time.time() - t0):.1f} fps", file=sys.stderr, flush=True)
fo.close()
print(f"done: {n} frames in {time.time() - t0:.0f}s", file=sys.stderr)
