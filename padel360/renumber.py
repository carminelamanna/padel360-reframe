"""After the editor has deleted the unwanted candidates, renumber the kept ones from 01 with no gaps.

Writes selected_moments.json (same order as the new numbers) in the work directory: from here on
analyze_clips.py, assemble.py and measure.py use it, and the editor's notes refer to the new numbers.
Usage: python renumber.py MOMENTS.json CANDIDATES_DIR
"""
import glob, json, os, sys
from common import WORKDIR

moments, folder = sys.argv[1], sys.argv[2]
C = json.load(open(moments))
old_list = {}
lp = os.path.join(folder, "list.txt")
if os.path.exists(lp):
    old_list = {l[:2]: l[4:].rstrip("\n") for l in open(lp) if l[:2].isdigit()}
new, lines = [], []
for k, f in enumerate(sorted(glob.glob(os.path.join(folder, "[0-9][0-9]_*.mp4"))), 1):
    base = os.path.basename(f); old = base[:2]
    c = dict(C[int(old) - 1]); c["old_number"] = old; new.append(c)
    os.rename(f, os.path.join(folder, f"{k:02d}" + base[2:]))
    lines.append(f"{k:02d}. {old_list.get(old, '')}")
    print(old, "->", f"{k:02d}")
json.dump(new, open(WORKDIR / "selected_moments.json", "w"), ensure_ascii=False, indent=1)
open(lp, "w").write("\n".join(lines) + "\n")
