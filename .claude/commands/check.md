---
description: Compare the current edit with the reference
---
Check the current edit. $ARGUMENTS

1. Run `uv run tools/check.py --project P` (add `--version N` for an older one).
2. Open every `look_at` image. Left is the reference, right is ours, at the same moment of the same shot.
3. Report in plain words: whether the cuts and texts land where the reference's do (it reports frames; one frame is about 1/30 of a second), and
   anything that looks off: subject cut out of frame, unreadable text, a clip that does not fit, clashing colour.
4. Unless this is a quick look in the middle of the work, send the `reviewer` agent the two video paths and nothing else.
5. `problems` must be fixed. `notes` need your judgement. Suggest fixes, or make them if you are in the middle of /match or /notes.
