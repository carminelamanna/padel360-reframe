"""Render a 9:16 (or any size) video from the two lenses, following a camera path CSV (t, yaw, pitch, hfov).

Usage: python render.py VIDEO.insv PATH.csv OUT.mp4 [--w 1080 --h 1920 --fs 2880 --bs 1440 --bitrate 16M]
For a full-quality export use --w 2160 --h 3840 --fs 3840 --bs 3840.
"""
import argparse, subprocess, sys, time
import numpy as np, cv2
import fisheye as F
from common import HWACCEL, VIDEO_ENCODER

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("path"); ap.add_argument("out")
ap.add_argument("--w", type=int, default=1080); ap.add_argument("--h", type=int, default=1920)
ap.add_argument("--fs", type=int, default=2880, help="decode resolution of the front lens")
ap.add_argument("--bs", type=int, default=1440, help="decode resolution of the back lens")
ap.add_argument("--bitrate", default="16M")
ap.add_argument("--debug", action="store_true", help="draw yaw/fov on the video")
a = ap.parse_args()

R = np.genfromtxt(a.path, delimiter=",", names=True)
fps = round(1 / np.median(np.diff(R["t"])))
start, dur = float(R["t"][0]), len(R) / fps


def decode(stream, size):
    cmd = ["ffmpeg", "-v", "error", *HWACCEL, "-ss", f"{start}", "-t", f"{dur}",
           "-i", a.video, "-map", f"0:{stream}", "-vf", f"fps={fps},scale={size}:{size}:flags=area",
           "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size * size * 3)


pf, pb = decode(1, a.fs), decode(0, a.bs)
enc = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{a.w}x{a.h}",
     "-r", str(fps), "-i", "-", "-ss", f"{start}", "-t", f"{dur}", "-i", a.video,
     "-map", "0:v", "-map", "1:a", *VIDEO_ENCODER, "-b:v", a.bitrate,
     "-c:a", "aac", "-b:a", "192k", "-shortest", a.out], stdin=subprocess.PIPE)

LW, LH = a.w // 4, a.h // 4      # maps computed at low resolution, then upscaled
sf, sb = a.fs / 3840, a.bs / 3840
last = None; maps = None; t0 = time.time()
for i, row in enumerate(R):
    bf = pf.stdout.read(a.fs * a.fs * 3); bb = pb.stdout.read(a.bs * a.bs * 3)
    if len(bf) < a.fs * a.fs * 3 or len(bb) < a.bs * a.bs * 3:
        break
    front = np.frombuffer(bf, np.uint8).reshape(a.fs, a.fs, 3)
    back = np.frombuffer(bb, np.uint8).reshape(a.bs, a.bs, 3)
    par = (round(row["yaw"], 2), round(row["pitch"], 2), round(row["hfov"], 2))
    if par != last:
        # maps are in pixels of the 3840 image: scale them to the decode resolution
        mxf, myf, mxb, myb, wf = F.make_maps(LW, LH, par[0], par[1], par[2], "stereo")
        up = lambda m: cv2.resize(m, (a.w, a.h), interpolation=cv2.INTER_LINEAR)
        maps = (up(mxf) * sf, up(myf) * sf, up(mxb) * sb, up(myb) * sb, up(wf))
        last = par
    img = F.render(front, back, maps)
    if a.debug:
        cv2.putText(img, f"t={row['t']:.1f} yaw={par[0]:.0f} fov={par[2]:.0f}", (20, 50), 0, 1.2, (0, 0, 255), 3)
    enc.stdin.write(img.tobytes())
    if i % 250 == 0:
        print(f"{i}/{len(R)} frames, {i / max(1e-6, time.time() - t0):.1f} fps", file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
print(f"done in {time.time() - t0:.0f}s -> {a.out}", file=sys.stderr)
