---
description: Cut a talking-to-camera video to its best lines
argument-hint: [video file(s)] [target length]
---
Make a talking edit. Input: $ARGUMENTS

1. You need the video file(s) and a target length. Ask for whatever is missing, and whether they want captions.
2. Run `talk.py FILES --project P --length SECONDS --list`. The first run downloads a speech model and listens to everything, so say it takes a while.
3. **Choose the lines yourself.** The list shows each line, when it was said and why the tool dropped it. The tool is good at finding retakes and
   fluffs, but it does not understand the point being made. Read it as an editor: a strong opening, the lines that carry the argument, a clean ending.
   Drop tangents. Keep the best take of each line. Keep them in spoken order unless moving one clearly helps.
4. Render with `--keep 1,4,5,9` and `--captions` if wanted. Kept lines must make sense read aloud one after another.
5. Run `check.py`, open the images, and fix misheard caption words: `edit.py --do 'text c4 words="right words"'`.
6. Show the path, the length against the target, and offer to list what was left out. If there was too little good material, say so.
