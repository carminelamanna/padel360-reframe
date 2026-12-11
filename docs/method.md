# Method

How a match goes from the SD card to a finished reel. Run the scripts from `padel360/`, with `PADEL360_WORKDIR` set.

## Working rules

1. **Never process the whole match in 8K.** Find the salient moments from audio and speech first (fast). Analyse and render only what the editor keeps.
2. **Short tests before long jobs.** Try every style change on one clip first.
3. **The editor decides.** They review the candidates, delete the ones they do not want, and write the exact seconds. Do not guess cuts from small frames.
4. **Measure, then watch.** Run `measure.py` before delivering. Target used so far: ball out ≤ 5%, hitter cut ≤ 10%.
5. **Read the source files directly from the card or disk.** Never copy the `.insv` files through a cloud drive.

## 1. Calibrate the mount (once per mount)

The world frame must be level: light poles and doors vertical, and yaw 0 / pitch −5 looking at the court across the net.

```bash
python ../tools/calibration_grid.py VIDEO.insv grid.jpg --t 600 --pitch0 -80,-75,-70
```

- **Calibration:** pick the best `pitch0` (and `tilt`, `roll`, `yaw0` if needed) and save them in `camera.json`.
- **Lenses:** check which lens sees which half of the court. If half of it is on the back lens, the detectors must read both lenses. `analyze_clips.py` always does.
- **Camera settings:** set them for this mount in `camera.json` → `director`. Use `configs/camera.example.json` as the starting point.

## 2. Score the audio of the whole match

Extract each file's audio as 16 kHz mono wav into `audio/`, then:

```bash
python audio_events.py VIDEO.insv $PADEL360_WORKDIR/audio/<video>_sounds.csv
python transcribe.py audio.wav $PADEL360_WORKDIR/audio/<video>_transcript.json
python find_marker.py $PADEL360_WORKDIR/markers.json audio1.wav audio2.wav audio3.wav
python moments.py $PADEL360_WORKDIR/moments.json --n 20
```

- **Marker word.** A player says a word aloud right after a funny action (we used "Coccodrillo"). The action before it always becomes a candidate, from 20 s before the word to 3 s after. Every occurrence counts, even in silence. Moments with laughter or shouts and no marker word are still candidates.
- **Advice to players:** say it loudly, once, near the camera.

## 3. Review the candidates

```bash
python candidates.py $PADEL360_WORKDIR/moments.json candidates/
```

- **Review:** numbered landscape clips of the whole court, plus `list.txt`. The editor deletes what they do not want.
- **Renumber:** then run `python renumber.py $PADEL360_WORKDIR/moments.json candidates/`. The kept clips get numbers 01..N with no gaps, and `selected_moments.json` is written in the same order.

## 4. Notes per clip

The editor writes one note per clip, typed or as a voice message. Each note covers what to keep, how long the clip lasts, who to keep in frame and when, and where to beep. The notes become `notes.json` (see `configs/notes.example.json`).

| Key | Meaning |
|---|---|
| `cuts` | `[[from, to], ...]` seconds from the start of the candidate clip; several pieces remove dead time |
| `focus` | `COLOUR:from:to[:hfov]`, `group:a+b+c:from:to`, `fixed:yaw:pitch:hfov:from:to` |
| `beep` | `[[from, to], ...]` seconds to mute and cover with a tone |

- **Shirt colours:** the editor tells which colour each player wears, and the notes use the colours: white, black, red, teal.
- **Time windows:** use `tools/contact_sheet.py` to find exact seconds. It shows frames with time and loudness.

Editing taste learned so far:

- **Funny actions:** trim them to the funny moment plus a few seconds before. Show intense rallies whole.
- **Reactions:** when someone celebrates, gets angry or says something that matters (even beeped), frame that person.
- **Players whole:** the player hitting the ball must be in frame whole, racket included.
- **Fence and net:** a bit of fence or net in frame is fine. Losing the action is not.

## 5. Analyse the kept clips

```bash
python analyze_clips.py candidates/ --only 01 02 05
```

It runs people and ball detection on both lenses, merges them, and scores the audio of each clip. With `--preview`, it also renders an automatic 9:16 version with no notes.

## 6. Tune and measure

```bash
python tune.py notes.json                       # camera paths only, then measure.py
SMOOTH=0.8 MAX_SPEED=90 python tune.py notes.json   # try other settings without editing camera.json
```

## 7. Assemble

```bash
python assemble.py notes.json reel.mp4
ASSEMBLE_RENDER="--w 2160 --h 3840 --fs 3840 --bs 3840 --bitrate 60M" python assemble.py notes.json reel_4k.mp4
```

- **Order:** clips are joined in match order.
- **J-cuts:** the next clip's audio starts 0.3 s before the cut.
- **Beeps:** the listed seconds are muted and covered with a 1 kHz tone.
- **4K:** for a 4K export, both lenses are decoded at full resolution.

## 8. Clean up

- **Trash the intermediates:** candidates and per-clip outputs. Keep the code, the models and the notes.
- **Store the reel:** keep only the 4K reel, on the external disk.
