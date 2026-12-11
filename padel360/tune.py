"""Recompute only the camera paths of all clips in the notes (no rendering, seconds) and measure them.

Director settings can be overridden with environment variables, e.g.
  SMOOTH=0.8 MAX_SPEED=90 python tune.py NOTES.json      # the slow camera that lost 26% of the ball
  SMOOTH=0.2 MAX_SPEED=400 LOOKAHEAD=0.7 python tune.py NOTES.json
"""
import glob, json, os, subprocess, sys
from common import CLIPS, HERE

NOTES = os.path.abspath(sys.argv[1])
N = json.load(open(NOTES))
for num, note in N.items():
    b = glob.glob(str(CLIPS / f"{num}_*_det.jsonl"))[0][:-len("_det.jsonl")]
    subprocess.run([sys.executable, "director.py", b + "_det.jsonl", b + "_ball.jsonl", b + "_path_final.csv",
                    "--sounds", b + "_sounds.csv", "--focus", *note.get("focus", [])],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, "measure.py", NOTES], cwd=HERE)
