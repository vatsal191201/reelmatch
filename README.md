# ReelMatch

Show it a reel whose edit you like. Give it a folder of your own clips. Get back a vertical video with the same cuts, pacing,
text style and look, made only from your footage.

ReelMatch is a folder you open in [Claude Code](https://claude.com/claude-code) or the Claude desktop app. Claude is the editor: it runs the
tools here, looks at the result next to the reference, fixes what is off, and takes your notes in plain English.

![Reference and result, shot by shot](examples/side_by_side.jpg)

*The bundled example. In each pair, the left is the reference and the right is the match. Both are computer-painted, so there is no one's footage here.*

## Install

You need a Claude plan that includes Claude Code, and about 2 GB of free disk space.

1. Download this folder (green **Code** button, **Download ZIP**, unzip) or `git clone` it.
2. Open the folder in Claude Code or in the Code tab of the Claude desktop app.
3. Type `/setup`.

Setup installs ffmpeg and a private Python environment, then renders a five-second test video to prove it all works. Allow about ten
minutes, depending on your connection. It is safe to run again. On a Mac without Homebrew, or on Linux where installing needs your password, it stops and tells you the one line to paste.

## Make a reel in three steps

1. **Match.** Type `/match`, then give it the reference (a video file or a link) and the folder with your clips.
2. **Say what the words should be.** Claude tells you where the reference has text and asks for yours, or suggests some.
3. **Give notes.** "Shorter." "Swap the third shot." "Make the text bigger." "Go back to the one before." Each change is a new
   version and none are thrown away.

The finished video is `projects/<name>/edits/v<number>/reel.mp4`: 1080x1920, **with no music**. Add a trending sound in the app when you post, and
line its beat up with the first cut. You can ask to keep the sound from your clips.

### Talking to camera

Type `/talk` with your recording and a length, such as "30 seconds". It writes down what you said, finds the retakes, pauses, "um"s and "let me start
again"s, keeps the best take of your best lines, and can burn in captions.

### All commands

| | |
|---|---|
| `/setup` | install everything and test it |
| `/match` | copy a reel's edit with your clips |
| `/notes` | change the edit (or just say it in the chat) |
| `/talk` | cut a talking video to length |
| `/check` | compare the edit with the reference again |

## What it copies

- **Cuts**, to the frame, at the reference's frame rate. If a cut is one frame away from the music's beat, it moves onto the beat.
- **Transitions:** hard cut, dissolve, whip blur, white flash, punch-in zoom, fade through black.
- **Text:** when it appears and leaves, position, size, colour, background plate, and the closest of four bundled fonts. The words are yours.
- **Movement:** shots are chosen to suit the reference's pans and energy, and slow zooms are added where it has them.
- **Look:** each clip is colour-matched toward the reference, so mixed cameras sit together.

From your folder it picks sharp, steady, well-lit moments and avoids repeats. Phone, drone and camera files can be mixed: any frame rate,
size or rotation, including HDR phone video.

## Privacy

- **Your video files stay on your computer.** Analysis, speech recognition and rendering all run there. ReelMatch has no server, account or tracking.
- **Claude does see some of it.** To judge an edit, Claude opens small still images from your clips and the reference, and reads the transcript of a
  talking video. Those go to Anthropic as part of your chat, under your Claude plan's terms, like any picture you attach.
- **Downloads:** setup fetches ffmpeg and Python packages. The first `/talk` fetches a speech model (about 500 MB). After that the tools work offline.
- **Links:** a reference link is downloaded only when you give one, and only to analyse it. The download is deleted straight after analysis. A small
  silent working copy stays for the side-by-side check, and Claude deletes that, and the comparison images, once you are happy with the edit.

Copy the edit, not the creator's work: ReelMatch never puts the reference's pictures, words or music into your video. Respect the terms of the site a link comes from.

## What it can't do

- Motion graphics, animated or word-by-word styled text, masks, split screens, stickers, speed ramps, 3D or tracked effects. You get the closest simple version.
- Emoji in on-screen text, and scripts outside Latin and Devanagari: the bundled fonts do not have them.
- Music. It never adds or copies any.
- Reading minds from pixels. It measures sharpness, light and steadiness. Claude looks at stills, not at the moving video, so watch the edit before posting.
- Unusual reels may need a correction. Slow dissolves between moving shots, and cuts between nearly identical shots, can be missed; text on busy pictures can be
  misread. Claude checks for this by eye, and you can tell it what it got wrong.
- Shaky footage is avoided, not stabilised. Wide clips are cropped to vertical, and centred on the largest face if there is one.
- Links to private or login-only posts often fail. Save or screen-record the reel and use the file.
- Very fast songs (above about 170 BPM) are counted at half speed. Cut times are unaffected.
- Photos are ignored; it only uses video.

A render takes roughly two to four times the video's length on a small two-core machine, and less on a recent laptop.

## Under the hood

Each step is a small command that prints JSON, so you can run it without Claude:

```sh
uv run examples/make_example.py          # paint a reference and ten clips into examples/work
uv run tools/analyze_reference.py examples/work/reference.mp4 --project demo
uv run tools/index_clips.py examples/work/clips --project demo
uv run tools/assemble.py --project demo --text t1="Slow mornings" --text t2="one bag\nzero rush" --text t3="COME ALONG"
uv run tools/check.py --project demo
uv run tools/edit.py --project demo --do "swap 3" --do "text t1 size=x1.3"
uv run tools/edit.py --project demo --undo
```

`check` does not trust the plan. It finds the cuts and reads the text again from the finished video and reports how many frames each one is off.

Tests use only synthetic video with known cut times, tempo and text: `uv run pytest`.

Built on [ffmpeg](https://ffmpeg.org), [PySceneDetect](https://www.scenedetect.com), [librosa](https://librosa.org), [OpenCV](https://opencv.org),
[RapidOCR](https://github.com/RapidAI/RapidOCR), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [yt-dlp](https://github.com/yt-dlp/yt-dlp).

## Licence

MIT, see [LICENSE](LICENSE). The fonts in `assets/fonts` are under the SIL Open Font License, included beside them.
