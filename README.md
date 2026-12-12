# padel360-reframe

<p align="center">
  <img src="docs/demo.gif" width="720" alt="Fixed wide view of the court next to the 9:16 virtual camera following the play">
</p>

**Left:** fixed wide view of the whole court, unwrapped from the 360° file. **Right:** the 9:16 virtual camera, steered automatically from ball and player detections (no editor notes on this clip).

Turns a 90-minute padel match filmed with an Insta360 X6 (360° camera) into a vertical 9:16 reel that follows the play, without manual keyframing in Insta360 Studio.

The camera sits on the side fence at net height and records everything. A virtual camera is then steered offline, from ball and player detections, and only the moments worth watching are rendered.

## Pipeline

```
.insv (two 3840×3840 fisheye streams + audio)
  ├─ audio only, whole match (fast) ───────────── laughter/shout/cheer scores (AST) + transcript (Whisper)
  │                                              + spoken marker word search
  ├─ moments.py → candidates.py ──────────────── numbered landscape clips of the whole court, for review
  ├─ editor deletes the boring ones, renumber.py, writes notes per clip (cuts, who to frame, beeps)
  ├─ analyze_clips.py, only on the kept clips ── people (YOLO11) and ball (yellow motion blobs + small CNN)
  │                                              on BOTH lenses, shirt colours, audio events
  ├─ director.py ────────────────────────────── camera path (yaw, pitch, FOV) per frame
  ├─ measure.py / tune.py ───────────────────── how much action the camera loses
  └─ assemble.py ────────────────────────────── 9:16 render, cuts, J-cuts, beeps → final reel (up to 4K)
```

Each stage is a small script in `padel360/`. The projection model is in `fisheye.py`: equidistant lenses, blended at the seam, with the world levelled by a per-mount calibration (`camera.json`).

### Ball detector

COCO's "sports ball" class fired on static balls, yellow signs and shoes, which kept the camera stuck on one side. The ball detector is built instead from:

- candidates: bright fluo-yellow pixels (HSV) that move across three consecutive frames;
- a 6-channel CNN (3 grey frames + colour patch, 48×48) that confirms them. It is trained on labels generated automatically from long, smooth trajectories (`build_dataset.py`, `autolabel.py`, `train_ball.py`);
- `tracks.py`, which links detections into trajectories and drops static points and candidates on players' feet.

The weights are in `models/ball_v1.pt` (420 KB).

#### Ball detector evaluation

Trained on five 90 s segments (A–E) of the 21/11/2026 match, validated on a held-out segment F of the same match. Segment F: 196,556 candidates, 1,668 balls.

| Detector on segment F | Precision | Recall |
|---|---|---|
| Candidates only (fluo-yellow pixels moving across 3 frames) | 0.009 | 1.00 |
| + CNN, threshold 0.5, negatives capped at 12,000 (the number logged during training) | 0.95 | 0.98 |
| + CNN, threshold 0.5, every candidate | 0.52 | 0.98 |
| + CNN, threshold 0.9, every candidate | 0.74 | 0.91 |

- **Labels:** generated automatically from long, smooth trajectories (`autolabel.py`). Validation labels come from the same heuristic, so these numbers measure agreement with it, not with a human.
- **Capped negatives:** the training script keeps at most 12,000 negatives per segment, including validation. That makes precision look much higher (0.95) than on the real candidate stream (0.52).
- **After the CNN:** `tracks.py` drops detections that are static or do not belong to a trajectory, which is meant to remove many of these false positives. Precision after tracking is not measured yet.
- **Reproduce:** `python tools/eval_ball.py seg_f.npz models/ball_v1.pt`.
- **Next:** a hand-labeled test set from a different match.

### Director

`director.py` works on the whole clip, so it already knows where the ball is going:

- **Ball gaps:** gaps shorter than 1.5 s are interpolated, so a ball crossing to the other court keeps being followed.
- **Look-ahead:** the target includes where the ball will be in the next 0.7 s.
- **Whole hitter:** the player hitting the ball must stay in frame whole, racket included. The player's half-width is estimated from the height of their box.
- **Widen, don't cut:** if ball and player do not fit, the view widens instead of cutting someone out.
- **End of a point:** when the ball is gone, the camera stays on the players near the last ball.
- **Editor focus:** notes can override it per time window. Follow a player by shirt colour (`white:14.5:18:55`), keep a group in frame (`group:white+black+teal:5:16`), or use a fixed view (`fixed:57:-6:48:10.5:15`). Following one player also keeps the players next to them whole.

## Evaluation

Watching renders is slow and subjective, so the director is measured. `measure.py` counts, frame by frame:

- **ball out:** the detected ball falls outside the frame;
- **hitter cut:** the player closest to the ball is cut, arm and racket included.

`tune.py` recomputes only the camera paths (seconds, no rendering), so settings can be compared quickly.

## Results

One match (05/12/2026): 3 files of 30 minutes, 25 candidates proposed, 21 kept, final reel 3:32 exported in 4K.

| Director setting | Ball out | Hitter cut |
|---|---|---|
| Slow camera (0.8 s smoothing, 90°/s) | 26% | 44% |
| Fast camera (0.3 s, 200°/s) | 17% | 27% |
| + 0.5 s look-ahead | 17% | 22% |
| Final: 0.2 s, 400°/s, 0.7 s look-ahead, FOV 65–110° | 16% | 15% |
| Final, excluding windows where the editor framed a person on purpose | **3%** | **10%** |

The first four rows count every frame of the 21 clips, focus windows included. The slow camera was a request to avoid "headache" pans: it looked calmer but lost a quarter of the ball, and the editor rejected it. Fast pans with look-ahead and a wider minimum FOV won.

Other numbers from the same match:

- **Spoken marker word:** a plain Whisper transcription found 1 of the 10 occurrences of the marker ("Coccodrillo", said aloud after a funny action). Repeating the prompt on every 15 s chunk found all 10 (`find_marker.py`).
- **Both lenses:** with this mount half of the court was on the back lens. Detecting on both lenses fixed a camera that never turned left.

## Limitations

- **Small test set:** two matches (21/11 and 05/12/2026) with two camera mounts. The ball detector was trained on the first, the director was measured on the second. The numbers show the method, not a benchmark.
- **What the metric misses:** it only sees what the ball detector sees. Frames where the ball is missed are not counted, and only the horizontal axis is checked.
- **Shirt colours:** the thresholds were tuned on one match and need clearly different shirts. A player lying on the floor is often not detected, which is why the `fixed` focus exists.
- **Exact moments:** finding the exact second of a fall or a shout is still manual. On court audio, Whisper word timestamps were unreliable, so `tools/contact_sheet.py` (frames + loudness) was faster.
- **4K:** the export is partly upscaled. The real detail of a vertical crop is about 1100–1300 px wide.
- **Platform:** developed on Apple Silicon. `mlx-whisper` is Mac only. The rest picks MPS, CUDA or CPU and falls back to software video codecs outside macOS, but it has not been tested there.
- **No unit tests yet:** the refactor to English was checked by comparing old and new camera paths on synthetic data (identical) plus an end-to-end run on a synthetic dual-lens video.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PADEL360_WORKDIR=~/padel360_work          # analysis outputs, audio, per-match config
mkdir -p $PADEL360_WORKDIR && cp configs/match.example.json $PADEL360_WORKDIR/match.json
cp configs/camera.example.json $PADEL360_WORKDIR/camera.json
cd padel360
```

Then follow [`docs/method.md`](docs/method.md): calibrate the mount, score the audio, review candidates, write notes, analyse, measure, assemble.

## Next

- Tag players automatically: each player says their name to the camera at the start of the match, and their shirt colours are learned from that.
- Detect the exact second of falls and shouts instead of finding them by hand.
- Unit tests, then a learned director trained on the editor's corrections (the notes are already logged per clip).

## License

MIT for this code. The person detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; its weights are downloaded separately and are not part of this repository.
