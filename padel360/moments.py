"""Rank the salient moments of the whole match from audio and speech only (fast: no video analysis).

Signals per second:
- sounds: laughter / shouts / cheering (AST scores, normalised per file)
- keywords in the transcript (apologies, swearing, compliments) - default list is Italian, set
  "speech_keywords" in match.json for another language
- spoken marker word (find_marker.py): the action just before it ALWAYS becomes a candidate,
  from 20 s before the word to 3 s after
Usage: python moments.py OUT.json [--n 20]
Inputs from the work directory: match.json, audio/<video>_sounds.csv, audio/<video>_transcript.json, markers.json
"""
import argparse, json, re
import numpy as np
from common import AUDIO, MATCH, WORKDIR, load_json

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

ITALIAN_KEYWORDS = [[r"scus", 2.0, "apology"],
                    [r"cazz|merd|porc|madonna|dio\b|minchia|vaff|stronz", 1.2, "swearing"],
                    [r"ahah|haha", 1.5, "laugh (speech)"],
                    [r"grande|bravo|che colpo|bella|vamos|punto", 0.8, "compliment"]]
KW = [(re.compile(rx, re.I), w, lab) for rx, w, lab in MATCH.get("speech_keywords", ITALIAN_KEYWORDS)]
BEFORE, AFTER = 20, 3          # clip window around a marker word (seconds)

markers = []
found = load_json("markers.json", [])
cands = []
for fi, vid in enumerate(MATCH["videos"], 1):
    R = np.genfromtxt(AUDIO / f"{vid}_sounds.csv", delimiter=",", names=True)
    T = int(R["t"].max()) + 3
    score = np.zeros(T); why = [set() for _ in range(T)]; text = [""] * T
    for g, wgt in (("laugh", 1.5), ("shout", 1.0), ("cheer", 1.2)):
        v = R[g]; z = (v - np.median(v)) / (np.percentile(v, 99) - np.median(v) + 1e-6)
        for t, zz in zip(R["t"].astype(int), z):
            if zz > 0.6:
                score[t] += wgt * min(zz, 3); why[t].add(g)
    tp = AUDIO / f"{vid}_transcript.json"
    S = json.load(open(tp)) if tp.exists() else []
    prev = None
    for s in S:
        if s["no_speech"] > 0.6 or s["text"] == prev: continue   # skip hallucinated repetitions
        prev = s["text"]; t = int(s["start"])
        for rx, wgt, lab in KW:
            if rx.search(s["text"]) and t < T:
                score[t] += wgt; why[t].add(lab); text[t] = (text[t] + " " + s["text"]).strip()
    for c in found:
        if c["file"] != fi: continue
        t = int(c["t"])
        near = [x for x in markers if x["file"] == fi and 0 <= t - x["t"] < 15]
        if near:                                         # said again shortly after: extend the same clip
            near[0]["after"] = max(near[0]["after"], t - near[0]["t"] + AFTER)
        else:
            markers.append(dict(file=fi, video=vid, t=t, score=99.0, reasons=["MARKER"],
                                text=c.get("word", ""), before=BEFORE, after=AFTER))
    sm = np.convolve(score, np.ones(5), "same")             # 5 s window
    taken = []
    for t in np.argsort(-sm):
        if sm[t] < 1.5: break
        if any(abs(t - u) < 25 for u in taken): continue
        taken.append(t)
        lo, hi = max(0, t - 6), min(T, t + 6)
        cands.append(dict(file=fi, video=vid, t=int(t), score=round(float(sm[t]), 2),
                          reasons=sorted(set().union(*why[lo:hi])),
                          text=" | ".join(x for x in text[lo:hi] if x)[:200]))
cands.sort(key=lambda c: -c["score"])
# marker moments always enter; the others only if they are not the same action
cands = markers + [c for c in cands if not any(c["file"] == x["file"] and 0 <= x["t"] - c["t"] < 25 for x in markers)]
cands = cands[:max(a.n, len(markers))]
print(f"marker words found: {len(markers)}")
cands.sort(key=lambda c: (c["file"], c["t"]))
json.dump(cands, open(a.out, "w"), ensure_ascii=False, indent=1)
for i, c in enumerate(cands, 1):
    m = (c["file"] - 1) * MATCH["minutes_per_file"] + c["t"] / 60
    print(f"{i:02d} file{c['file']} {c['t'] // 60:02d}:{c['t'] % 60:02d} (match min {m:4.1f}) score {c['score']:5.1f} "
          f"{','.join(c['reasons'])} | {c['text'][:70]}")
