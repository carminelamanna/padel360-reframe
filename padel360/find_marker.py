"""Find every time a player says the spoken marker word (default: "Coccodrillo") during the match.

The marker is said right after a fun action, so that action always becomes a candidate clip.
Whisper receives the marker as prompt on EVERY 15 s chunk (10 s hop): in a normal transcription the
prompt only conditions the first 30 s and the word gets lost in court noise.
Usage: python find_marker.py OUT.json AUDIO1.wav AUDIO2.wav ... [--word Coccodrillo] [--regex ...]
Output: [{"file": n, "t": seconds, "word": "..."}, ...]
"""
import argparse, json, re
import librosa, mlx_whisper

# fuzzy match for the Italian word "coccodrillo" and the ways Whisper misspells it
DEFAULT_REGEX = r"c[ou]c+[ou]?\s?-?d?r[iy]l+[oiu]|cro?c+o\s?dil|coc+o\s?dr|[ckq]u?[aeiou]?\s?[ckq]?[ou]?a?d?rill[oiu]"

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("files", nargs="+")
ap.add_argument("--word", default="Coccodrillo"); ap.add_argument("--regex", default=DEFAULT_REGEX)
ap.add_argument("--language", default="it")
a = ap.parse_args()
MARK = re.compile(a.regex, re.I)
SR, WIN, HOP = 16000, 15, 10
found = []
for k, path in enumerate(a.files, 1):
    y = librosa.load(path, sr=SR)[0]
    for s in range(0, max(1, int(len(y) / SR) - 2), HOP):
        r = mlx_whisper.transcribe(y[s * SR:(s + WIN) * SR], path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                   language=a.language, condition_on_previous_text=False, word_timestamps=True,
                                   initial_prompt=f"{a.word}!")
        for seg in r["segments"]:
            for w in seg.get("words", []):
                if MARK.search(w["word"]):
                    t = round(s + w["start"], 2)
                    if not any(f["file"] == k and abs(f["t"] - t) < 3 for f in found):
                        found.append({"file": k, "t": t, "word": w["word"].strip()})
                        print(k, f"{int(t // 60):02d}:{t % 60:05.2f}", w["word"].strip(), flush=True)
json.dump(found, open(a.out, "w"), ensure_ascii=False, indent=1)
print("found", len(found))
