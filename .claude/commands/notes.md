---
description: Change the edit in plain English
argument-hint: [what to change]
---
The user has a note on the current edit: $ARGUMENTS

1. Find the project (the one in this conversation, else the most recently changed in `projects/`). Look at the current plan if you are unsure which
   shot or text they mean. "The third shot" is shot 3. "The beach one" means you look.
2. Turn the note into operations and run them together as one version, keeping their words:
   `uv run tools/edit.py --project P --note "their words" --do "swap 3" --do "text t1 size=x1.3"`

   | They say | You run |
   |---|---|
   | shorter / 10 seconds max | `shorter 20%` / `shorter 10` |
   | swap the third shot / use the dog clip there | `swap 3` / `swap 3 clip=dog` |
   | make the text bigger | `text t1 size=x1.3`, for every text unless they named one |
   | text lower / yellow / says X | `text t1 y=0.7` / `text t1 color=#ffd400` / `text t1 words="X"` |
   | other word in the big title / title bigger | `title words="RIVER"` / `title size=x1.2` |
   | lose the white flashes / that one flash | `effect object_flash off` / `effect e12 off` |
   | the person is cut off / aim higher | `focus 3 0.5 0.3` |
   | too orange / colours too strong | `grade 0.35` |
   | hold on the last shot longer | `length 7 2.5` |
   | go back / undo | `--undo` on its own |

   In an edit built of layers, places are called s1, s2 and so on (the check pictures carry the names). The same operations work, and also:

   | They say | You run |
   |---|---|
   | put that clip in the big window instead | `exchange s4 s9` |
   | slow that one down / darker / no sound there | `speed s4 0.5` / `lift s4 -0.3` / `mute s4` |
   | lose the little cross / the frame | `hide cross` |
   | take out that second | `cut 4.2 5.2` |
   | use their song / my song / no sound | `sound track file=PATH` / `sound none`, with the warning in CLAUDE.md |

   `uv run tools/edit.py --help` lists everything. For anything it cannot do, copy the current `edit_plan.json`, edit the copy and render it with
   `assemble.py --project P --plan COPY`.
3. In a talking edit, shots are sentences. Choosing other lines or another length means running `talk.py` again.
4. Run `check.py` and open the images before replying. Then say what changed in one or two sentences and give the new path.
   Timing that differs from the reference because they asked for it is not a fault.
