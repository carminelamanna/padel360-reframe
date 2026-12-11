# Lessons

What did not work, and why. Most of these came from the editor watching a render and saying what was wrong.

## Camera direction

- **A slow camera loses the game.** Smoothing of 0.8 s and 90°/s looked calm, but the ball was out of frame 26% of the time and the hitter was cut 44% of the time. The editor preferred fast pans to missed action. Final setting: 0.2 s, up to 400°/s, with 0.7 s of look-ahead.
- **Use the future.** The video is already recorded, so the director can frame where the ball is going, not only where it is. This removed most late pans.
- **Never fall back to the centre when unsure.** Early versions returned to a wide centre view whenever the ball was lost for a moment. That was exactly when the play moved to the other court. Interpolating short gaps and holding the last play area at the end of a point fixed it.
- **Frame the player, not the player's centre.** A fixed margin around the box centre cut the racket of near players. The player's half-width is now estimated from the box height.
- **Widen instead of cutting.** When ball and player do not fit, the view widens. A border limit that made the frame narrower near the fence was the cause of a cut racket.
- **Focus must include neighbours.** Following one player tightly cut their teammate standing next to them. The focus now keeps everyone within 20° whole.
- **A global "smart" rule can be worse than a local one.** A director that framed both players of the receiving half looked good on paper, but the editor disliked it as a style. It was kept only where the default cut people.

## Detection

- **Generic "sports ball" detections are not enough.** They fired on balls lying on the ground, yellow signs and shoes. Motion plus colour plus a small trained CNN worked.
- **The turf is yellow-green too.** A brightness threshold (V > 160) separates the fluo ball from the turf.
- **Read both lenses.** With one mount half of the court was on the back lens. The detector only read the front lens, so the camera never turned to that side.
- **Detection boxes in raw fisheye frames can be rotated.** People near the edge of the circle can appear sideways or upside down. Feet and head are taken as the lowest and highest point of the box in world coordinates, and shirt colour from the centre of the box.
- **Lying people disappear.** YOLO often misses someone on the floor, which is usually the funniest moment. A fixed view covers it.

## Calibration

- **Calibrate on true verticals.** Light poles and door frames must be vertical in the virtual view. A wrong horizon is the first thing viewers notice.
- **A new mount needs a new calibration.** The second match had the camera upside down and leaning: every view showed the ceiling until a world pitch correction (`pitch0`) was added.

## Audio and speech

- **Whisper's prompt only conditions the first 30 s** when `condition_on_previous_text=False`. A spoken marker word was found once in a whole transcription. With the prompt repeated on every 15 s chunk it was found all 10 times.
- **A prompt full of expected words makes Whisper hallucinate them.** A prompt with "Yes! No!" produced dozens of fake "Yes!". A neutral prompt produced garbage instead. For exact moments, loudness plus frames was faster and more reliable.
- **Sound-based keyword spotting (wav2vec2 + DTW) was not decisive** on court audio and was dropped.

## Workflow

- **Ask the editor for exact seconds.** Cuts guessed from small frames were wrong.
- **One note per clip beats a global style.** Short notes ("at the end the player in white falls, keep them in frame") turned into focus windows. They also made the editor's taste explicit, which is what an automatic version will need to learn.
- **Measure before delivering.** The editor kept reporting lost action that was hard to see in a contact sheet. A per-clip percentage made the problem and the fix visible in minutes.
