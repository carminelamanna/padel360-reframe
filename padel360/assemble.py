"""Final reel from the editor's notes: cuts (several pieces per clip allowed), people to keep in frame,
beeps over swearing, clips in match order, J-cuts between clips (the next clip's audio starts 0.3 s early).

Usage: python assemble.py NOTES.json OUT.mp4
NOTES.json: {"01": {"cuts": [[11, 19]], "focus": ["white:14.5:18:55"], "beep": [[15.8, 17.3]]}, ...}
  - cuts:  seconds from the start of the candidate clip (the same seconds the editor sees)
  - focus: see director.py (COLOUR:from:to[:hfov], group:..., fixed:...)
  - beep:  seconds to mute and cover with a 1 kHz tone
Render options via $ASSEMBLE_RENDER, e.g. "--w 2160 --h 3840 --fs 3840 --bs 3840 --bitrate 60M" for 4K.
The clips must be analysed first (analyze_clips.py).
"""
import glob, json, os, subprocess, sys
import numpy as np
from common import CLIPS, MATCH, WORKDIR, HERE, source_video

NOTES, OUT = sys.argv[1], sys.argv[2]
MIN_FILE = MATCH.get("minutes_per_file", 30)
C = json.load(open(WORKDIR / "selected_moments.json"))
N = json.load(open(NOTES))
py = sys.executable
J = 0.3                    # seconds the next clip's audio starts before the video cut (J-cut)

clips = []
for num, note in N.items():
    c = C[int(num) - 1]
    name = os.path.basename(glob.glob(str(CLIPS / f"{num}_*_det.jsonl"))[0])[:-len("_det.jsonl")]
    s0 = max(0, c["t"] - c.get("before", 10))
    clips.append(((c["file"] - 1) * MIN_FILE * 60 + s0, num, name, c["file"], s0, note))
clips.sort()

parts = []   # (9:16 piece, source file, absolute start, duration, beeps)
for _, num, name, fi, s0, note in clips:
    b = str(CLIPS / name)
    path = b + "_path_final.csv"
    subprocess.run([py, "director.py", b + "_det.jsonl", b + "_ball.jsonl", path, "--sounds", b + "_sounds.csv",
                    "--focus", *note.get("focus", [])], cwd=HERE, check=True)
    R = np.genfromtxt(path, delimiter=",", names=True)
    src = source_video(fi)
    for k, (a, z) in enumerate(note["cuts"]):
        keep = (R["t"] >= s0 + a) & (R["t"] < s0 + z)
        cut = f"{b}_cut{k}.csv"
        with open(cut, "w") as fo:
            fo.write("t,yaw,pitch,hfov\n")
            for r in R[keep]: fo.write(f"{r['t']:.3f},{r['yaw']:.2f},{r['pitch']:.2f},{r['hfov']:.2f}\n")
        out = f"{b}_piece{k}.mp4"
        subprocess.run([py, "render.py", src, cut, out, *os.environ.get("ASSEMBLE_RENDER", "--bitrate 14M").split()],
                       cwd=HERE, check=True, stderr=subprocess.DEVNULL)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=duration",
                                    "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip())
        parts.append((out, src, float(R["t"][keep][0]), dur, [(s0 + x0, s0 + x1) for x0, x1 in note.get("beep", [])]))
        print(f"clip {num} piece {k}: {a}-{z}s ({dur:.1f}s)", flush=True)

# video: plain concatenation
lst = CLIPS / "final_list.txt"
open(lst, "w").write("".join(f"file '{p[0]}'\n" for p in parts))
video = str(CLIPS / "final_video.mp4")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-an", "-c", "copy", video], check=True)

# audio: each piece taken from the source with 0.3 s extra before, overlapping the end of the previous piece
inputs, filt, pos, beeps = [], [], 0.0, []
for i, (_, src, t0, dur, bips) in enumerate(parts):
    pre = J if i > 0 else 0.0
    inputs += ["-ss", f"{t0 - pre:.3f}", "-t", f"{dur + pre:.3f}", "-i", src]
    fin = f"afade=t=in:d={J}," if i > 0 else ""
    fout = f"afade=t=out:st={dur + pre - J:.3f}:d={J}," if i < len(parts) - 1 else ""
    delay = int(round((pos - pre) * 1000))
    mute = ""
    for b0, b1 in bips:                        # swearing: audio to zero and a beep on top
        x0, x1 = max(b0, t0) - t0 + pre, min(b1, t0 + dur) - t0 + pre
        if x1 > x0:
            mute += f"volume=enable='between(t,{x0:.2f},{x1:.2f})':volume=0,"
            beeps.append((pos + x0 - pre, x1 - x0))
    filt.append(f"[{i}:a]aresample=48000,{mute}{fin}{fout}adelay={delay}|{delay}[a{i}]")
    pos += dur
for k, (bs, bd) in enumerate(beeps):
    j = len(parts) + k
    inputs += ["-f", "lavfi", "-t", f"{bd:.2f}", "-i", "sine=frequency=1000:sample_rate=48000"]
    dl = int(round(bs * 1000))
    filt.append(f"[{j}:a]volume=0.25,aformat=channel_layouts=stereo,adelay={dl}|{dl}[a{j}]")
na = len(parts) + len(beeps)
filt.append("".join(f"[a{i}]" for i in range(na)) + f"amix=inputs={na}:normalize=0:duration=longest,atrim=0:{pos:.3f}[a]")
print("beeps:", [(round(b, 1), round(d, 1)) for b, d in beeps])
audio = str(CLIPS / "final_audio.m4a")
subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filt), "-map", "[a]",
                "-c:a", "aac", "-b:a", "192k", audio], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", audio, "-map", "0:v", "-map", "1:a", "-c", "copy",
                "-shortest", OUT], check=True)
print(f"done -> {OUT} ({pos:.1f}s, {len(parts)} pieces)")
