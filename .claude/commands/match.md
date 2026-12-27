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
   Look at the `effects` too: a title inside the scene, flashes, a silhouette, a grid, word-by-word captions. Delete one that is not real.
   Describe the edit to the user in two or three sentences: length, number of shots, pace, text, effects, feel.
   Then run `recipe.py --project P`. If it answers `made_of_layers: true`, the edit has windows, cards, tiles, cut-outs or moving frames. Open its pictures, and
   correct what it got wrong as in `docs/recipes.md`, two or three rounds. If it says false but you can see such things, it is wrong: correct it.
   If the user names a saved style instead of a reference, run `recipe.py --style NAME --project P` and skip steps 2 and 3.
4. **Clips.** Run `index_clips.py` on their folder and open the moment sheets. Mention files that were skipped or unusable.
   Leave out what nobody would want posted (private rooms, documents, screens, number plates, strangers up close, unflattering moments):
   run it again with `--leave-out NAME "NAME:3-7"`.
5. **Words.** For each text in the reference, ask what theirs should say, offering a suggestion of similar length that fits their footage.
   The big title in the scene needs one short word, plus a few words for the small line by it; word-by-word captions need one sentence.
   One message, all texts. If they say "you choose", choose. Never reuse the reference's wording. No text in the reference means skip this.
6. **Assemble.** Hand the edit to the specialist that fits the reference: `montage-editor` (short and fast), `vlog-editor` (a story in order) or
   `talking-editor` (speech). Use `--title "WORD" --subline "small line" --captions "sentence"` for effects, and one `--text id="words"` per ordinary
   text (`\n` makes a new line). `--subject "our beach holiday"` if the clips are mixed. The video keeps the reference's own shape; add `--vertical`
   for 1080x1920, which is what most people want for posting: ask if the reference is not upright. Add `--audio clips` only if they want the clips' sound.
   For a layered edit use only `--text id="words"`, `--subject`, `--shape 1080x1920` and, if asked, `--sound`. Nobody but you sees that it is another kind of edit.
   Open the still pictures it returns and swap footage by eye: many small pictures side by side need contrast, a face where the reference has a face, no repeats.
7. **Check.** Run `check.py`, open its images, and judge as an editor: does each shot suit its slot, is the subject in frame, is text readable, do the
   colours belong together? Fix problems with `edit.py` and check again. Two or three rounds is normal.
   Then `colourist` if the clips came from different cameras or times of day.
8. **Review.** Send the `reviewer` agent the path of the reference and of `reel.mp4`, the subject if the user stated one, and nothing else. Do not explain your
   choices to it. If it fails the edit, fix it and send the new video. After three failures, show the user the best one and say what is still wrong.
9. **Show it.** Give the path to `reel.mp4`, say in a line or two how close it is, and pass on any warning that matters. Remind them it has no
   music (unless they asked for it) so they can add a trending sound in the app. Invite notes in plain words.
   For a layered edit also say what was copied, what is only close, and what was not copied, from the `copied`, `approximated` and `not_copied` lists.
   Offer to keep the style for next time.
10. When they are happy and the reference came from a link, run `fetch_reference.py --forget --project P`.
