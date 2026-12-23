---
description: Copy a reel's edit using your own clips
argument-hint: [reference video or link] [folder of clips]
---
Match a reel. Input: $ARGUMENTS

1. **Get the inputs.** You need a reference (file or link) and a folder of the user's clips. Ask for what is missing. Choose a short project
   name yourself.
2. **Reference.** For a link, run `fetch_reference.py`, then analyse the file it reports with `--delete-source`. For a file, run
   `analyze_reference.py` on it. If the link fails, ask the user to save or screen-record the reel and give you that file.
3. **Look.** Open every `look_at` image. Compare them with the shots and texts reported and correct the pattern if needed (see CLAUDE.md).
   Describe the edit to the user in two or three sentences: length, number of shots, pace, text, feel.
4. **Clips.** Run `index_clips.py` on their folder and open the moment sheets. Mention files that were skipped or unusable.
5. **Words.** For each text in the reference, ask what theirs should say, offering a suggestion of similar length that fits their footage.
   One message, all texts. If they say "you choose", choose. Never reuse the reference's wording. No text in the reference means skip this.
6. **Assemble** with one `--text id="words"` per text (`\n` makes a new line). Add `--audio clips` only if they want the clips' sound.
7. **Check.** Run `check.py`, open its images, and judge as an editor: does each shot suit its slot, is the subject in frame, is text readable, do the
   colours belong together? Fix problems with `edit.py` and check again. Two or three rounds is normal.
8. **Show it.** Give the path to `reel.mp4`, say in a line or two how close it is, and pass on any warning that matters. Remind them it has no
   music so they can add a trending sound in the app. Invite notes in plain words.
9. When they are happy and the reference came from a link, run `fetch_reference.py --forget --project P`.
