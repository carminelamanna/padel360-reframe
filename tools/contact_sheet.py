"""Contact sheet of a clip: frames with timestamp and loudness (dB), to find exact moments by eye.

On court audio Whisper is unreliable for single words (noise, shouts, several voices). A grid of frames
plus the loudness of each frame finds "the shout", "the fall" or "the hit" much faster.
Usage: python tools/contact_sheet.py CLIP.mp4 OUT.jpg --from 4 --to 16 --fps 2
"""
import argparse, subprocess
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("out")
ap.add_argument("--from", dest="t0", type=float, default=0); ap.add_argument("--to", dest="t1", type=float, default=16)
ap.add_argument("--fps", type=float, default=2); ap.add_argument("--cols", type=int, default=6)
a = ap.parse_args()
W, H = 400, 225
raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.t0), "-t", str(a.t1 - a.t0), "-i", a.clip,
                      "-vf", f"fps={a.fps},scale={W}:{H}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                     capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).copy()
pcm = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a.t0), "-t", str(a.t1 - a.t0), "-i", a.clip,
                      "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
y = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
for i, im in enumerate(fr):
    t = a.t0 + i / a.fps
    s = y[int((t - a.t0) * 8000):int((t - a.t0 + 1 / a.fps) * 8000)]
    db = 20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-6) if len(s) else -99
    cv2.putText(im, f"{t:.1f}s {db:.0f}dB", (5, 22), 0, 0.7, (0, 255, 255), 2)
rows = -(-len(fr) // a.cols)
pad = np.zeros((rows * a.cols - len(fr), H, W, 3), np.uint8)
g = np.concatenate([fr, pad]).reshape(rows, a.cols, H, W, 3).transpose(0, 2, 1, 3, 4).reshape(rows * H, a.cols * W, 3)
cv2.imwrite(a.out, g, [cv2.IMWRITE_JPEG_QUALITY, 70])
print("saved", a.out)
