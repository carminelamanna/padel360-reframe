"""Analyse the selected clips: players and ball on BOTH lenses, plus audio events.

Both lenses matter: depending on how the camera is mounted, half of the court can be on the back lens,
and a detector that only reads one lens leaves the camera stuck on one side.
Usage: python analyze_clips.py CANDIDATES_DIR [--only 01 05 ...] [--preview OUT_DIR]
  --preview  also renders a quick 9:16 version of each clip with the automatic director (no notes)
Outputs go to $PADEL360_WORKDIR/clips/<clip name>_{det,ball,sounds}.*
"""
import argparse, glob, json, os, subprocess, sys
from common import CLIPS, WORKDIR, HERE, model_path, source_video

ap = argparse.ArgumentParser(); ap.add_argument("candidates")
ap.add_argument("--only", nargs="*", default=None, help="clip numbers to analyse")
ap.add_argument("--preview", help="folder for automatic 9:16 previews")
a = ap.parse_args()
CLIPS.mkdir(parents=True, exist_ok=True)
py = sys.executable
run = lambda *c: subprocess.run([py, *c], check=True, cwd=HERE, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


def merge(base, key):
    """Merge, line by line (same timestamps), the detections of the two lenses."""
    A = [json.loads(l) for l in open(base + "_front.jsonl")]; B = [json.loads(l) for l in open(base + "_back.jsonl")]
    with open(base + ".jsonl", "w") as fo:
        for x, y in zip(A, B):
            fo.write(json.dumps({"t": x["t"], key: x[key] + y[key]}) + "\n")


C = json.load(open(WORKDIR / "selected_moments.json"))
for f in sorted(glob.glob(os.path.join(a.candidates, "[0-9][0-9]_*.mp4"))):
    num = os.path.basename(f)[:2]
    if a.only and num not in a.only: continue
    c = C[int(num) - 1]; name = os.path.basename(f)[:-4]
    v = source_video(c["file"])
    s0 = max(0, c["t"] - c.get("before", 10)); d = c.get("before", 10) + c.get("after", 6)
    b = str(CLIPS / name)
    for L in ("front", "back"):
        run("detect_players.py", v, f"{b}_det_{L}.jsonl", "--start", str(s0), "--dur", str(d), "--lens", L)
        run("detect_ball.py", v, model_path("ball_v1.pt"), f"{b}_ball_{L}.jsonl", "--start", str(s0), "--dur", str(d), "--lens", L)
    merge(b + "_det", "det"); merge(b + "_ball", "balls")
    run("audio_events.py", v, b + "_sounds.csv", "--start", str(s0), "--dur", str(d))
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        run("director.py", b + "_det.jsonl", b + "_ball.jsonl", b + "_path.csv", "--sounds", b + "_sounds.csv")
        run("render.py", v, b + "_path.csv", os.path.join(a.preview, name + "_9x16.mp4"), "--bitrate", "14M")
    print("analysed", name, flush=True)
