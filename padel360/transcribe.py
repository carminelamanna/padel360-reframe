"""Transcribe the match speech with timestamps (Whisper large-v3-turbo via MLX, Apple Silicon).

Usage: python transcribe.py AUDIO.wav OUT.json [--language it] [--prompt "..."]
Note: with condition_on_previous_text=False the prompt only conditions the first 30 s window.
To find a spoken marker word reliably use find_marker.py, which repeats the prompt on every chunk.
"""
import argparse, json
import mlx_whisper

ap = argparse.ArgumentParser()
ap.add_argument("audio"); ap.add_argument("out")
ap.add_argument("--language", default="it")
ap.add_argument("--prompt", default="Padel match among friends. Laughs, shouts, comments.")
a = ap.parse_args()

r = mlx_whisper.transcribe(a.audio, path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                           language=a.language, word_timestamps=False, condition_on_previous_text=False,
                           initial_prompt=a.prompt)
segs = [{"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip(),
         "no_speech": round(s.get("no_speech_prob", 0), 2)} for s in r["segments"]]
json.dump(segs, open(a.out, "w"), ensure_ascii=False, indent=0)
print(len(segs), "segments")
