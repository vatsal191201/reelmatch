# ReelMatch

Show it a reel whose edit you like. Give it a folder of your own clips. Get back a video with the same cuts, pacing,
text style, effects and look, made only from your footage.

ReelMatch is a folder you open in [Claude Code](https://claude.com/claude-code) or the Claude desktop app. Claude is the editor: it runs the
tools here, looks at the result next to the reference, fixes what is off, and takes your notes in plain English.

![ReelMatch: a saved night-city reel and the same edit made from beach clips, cutting together](docs/demo.gif)

[Full video (24 seconds, 1080p, with sound)](docs/demo.mp4)

*Left: the reel to copy. Right: ReelMatch's version from 20 beach clips, with a new title. It found the cuts, title, flashes and outline; most of the shots were then
chosen with notes. The video trims and pauses both sides alike. The phone and chat box in it are illustrations. All footage is free stock from
[Mixkit](https://mixkit.co/license/#videoFree).*

![Reference and result, shot by shot](examples/side_by_side.jpg)

*The bundled example. In each pair, the left is the reference and the right is the match. Both are computer-painted, so there is no one's footage here.*

## Install

You need a Claude plan that includes Claude Code, and about 2.5 GB of free disk space and 8 GB of memory.

1. Download this folder (green **Code** button, **Download ZIP**, unzip) or `git clone` it.
2. Open the folder in Claude Code or in the Code tab of the Claude desktop app.
3. Type `/setup`.

Setup installs ffmpeg, a private Python environment and four small picture models (260 MB), then renders a five-second test video to prove it all works. Allow ten to fifteen
minutes, depending on your connection. It is safe to run again. On a Mac without Homebrew, or on Linux where installing needs your password, it stops and tells you the one line to paste.

## Make a reel in three steps

1. **Match.** Type `/match`, then give it the reference (a video file or a link) and the folder with your clips.
2. **Say what the words should be.** Claude tells you where the reference has text and asks for yours, or suggests some.
3. **Give notes.** "Shorter." "Swap the third shot." "Make the text bigger." "Go back to the one before." Each change is a new
   version and none are thrown away.

The finished video is `projects/<name>/edits/v<number>/reel.mp4`, in the reference's own shape or 1080x1920 if you ask, **with no music**. Add a trending sound in the app when you post, and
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

Behind the commands are specialists: an editor each for short montages, vlogs and talking videos, a colourist, and a reviewer who is shown only the
reference and the finished video, so it cannot be talked into liking the edit.

## What it copies

- **Cuts**, to the frame, at the reference's frame rate. If a cut is one frame away from the music's beat, it moves onto the beat.
- **Transitions:** hard cut, dissolve, whip blur, white flash, punch-in zoom, fade through black.
- **Text:** when it appears and leaves, position, size, colour, background plate, and the closest of eight bundled fonts. The words are yours.
- **Effects**, placed on things in *your* footage:
  - a big title set inside the scene, behind people and whatever else stands in front of it
  - objects that flash to a flat colour, with the fill stuck to the object as the camera moves
  - letters of the title flashing one by one
  - the silhouette of the next shot's person, where they are about to stand
  - rapid bursts, grids of moments, captions that arrive word by word, black and white turning to colour, negatives, light leaks
- **Movement:** shots are chosen to suit the reference's pans and energy, and slow zooms are added where it has them.
- **Look:** each clip is colour-matched toward the reference, so mixed cameras sit together.
- **Edits built in layers:** split screens, walls of tiles that change one by one, cards and windows that slide, grow or shrink, a sharp picture over its own blur, photographs lying at an angle, circles and borders that uncover the next shot, pictures inside pictures, people cut
  out and laid over a colour, coloured frames, freezes, speed changes, flashes where two pictures mix.

For a layered edit, ReelMatch writes down how the reference is built, then proves it: it rebuilds the reference's own frames from that description and scores how much
it explains, and Claude is shown the parts it does not. After a job you are told what was copied, what is close and what was left out. How it works: [docs/recipes.md](docs/recipes.md).

Like a style? Say "save this style as sunday" and later "use my sunday style on these clips". Styles are kept on your computer and hold no pictures, words or music from the reel they came from.

From your folder it picks sharp, steady, well-lit moments that belong to the same story, runs the day forwards, and avoids repeats. Phone, drone and camera files can be mixed: any frame rate,
size or rotation, including HDR phone video.

## Privacy

- **Your video files stay on your computer.** Analysis, speech recognition and rendering all run there. ReelMatch has no server, account or tracking.
- **Claude does see some of it.** To judge an edit, Claude opens small still images from your clips and the reference, and reads the transcript of a
  talking video. Those go to Anthropic as part of your chat, under your Claude plan's terms, like any picture you attach.
- **Downloads:** setup fetches ffmpeg and Python packages. The picture models come from Hugging Face and GitHub and run on your computer. The first `/talk` fetches a speech model (about 500 MB). After that the tools work offline.
- **Links:** a reference link is downloaded only when you give one, and only to analyse it. The download is deleted straight after analysis. A small
  silent working copy stays for the side-by-side check, and Claude deletes that, and the comparison images, once you are happy with the edit.

Copy the edit, not the creator's work: ReelMatch never puts the reference's pictures, words into your video, nor its music unless you ask for it. Respect the terms of the site a link comes from.

## What works only partly

- **Flashes** look for things with a clear edge that stand in front of something: trees, rocks, towers, boats. Footage without such things gets fewer flashes,
  and it says so. In a reference, a flash on something moving fast, or a very small one, can be missed.
- **Titles** go behind what is nearer the camera. Fine hair and thin railings are approximate.
- **Word-by-word captions:** in a hard test (a lyric video) it caught about two words in three. Mixed fonts within a line are matched loosely. Claude fills gaps by eye.
- **Grids** are found and refilled, but a silhouette or effect laid over a grid can be missed.
- **Layered edits** vary. Tiles, cards and strips read well. Two things are often misread: the moment a new strip slides in over another, and objects that
  appear one by one in the same shot, which can come out as flat shapes. Claude is shown these places and corrects them by eye.
- **Light leaks** were only ever tested on painted video.

## What it can't do

- Stickers, 3D, torn or glitched pictures, and effects that follow a moving body part. You get the closest simple version. In layered edits, slanted split screens, windows that are on screen for
  only a few frames, or that hold nothing but sky or blur, can be missed, and film grain and soft glow are matched loosely.
- Emoji in on-screen text, and scripts outside Latin and Devanagari: the bundled fonts do not have them.
- Music, unless you ask. Edits come out silent. Ask for the reference's sound, or a song file of yours, and it is laid in with a warning: it is not yours, and apps may mute it.
- Reading minds from pixels. It measures sharpness, light and steadiness. Claude looks at stills, not at the moving video, so watch the edit before posting.
- Unusual reels may need a correction. Slow dissolves between moving shots, and cuts between nearly identical shots, can be missed; text on busy pictures can be
  misread. Claude checks for this by eye, and you can tell it what it got wrong.
- Shaky footage is avoided, not stabilised. Wide clips are cropped to fit, and centred on the largest face or person if there is one.
- Links to private or login-only posts often fail. Save or screen-record the reel and use the file.
- Very fast songs (above about 170 BPM) are counted at half speed. Cut times are unaffected.
- Photos are ignored; it only uses video.

On a four-core machine without a graphics card, a 12-second reel with every effect took about six minutes from start to finish: 40 seconds to read the
reference, one to two minutes to look through 16 clips, two and a half to four minutes to choose, place and render, and about a minute to check and review.
4K, 60 fps HDR clips are at the slow end. Changing one thing later only renders again. Memory stays under 2 GB for these. An edit with hundreds of small pictures takes longer:
about seven minutes to read and up to a quarter of an hour to render.

## Under the hood

Each step is a small command that prints JSON, so you can run it without Claude:

```sh
uv run examples/make_example.py          # paint a reference and ten clips into examples/work
uv run tools/analyze_reference.py examples/work/reference.mp4 --project demo
uv run tools/recipe.py --project demo    # only matters for edits built in layers
uv run tools/index_clips.py examples/work/clips --project demo
uv run tools/assemble.py --project demo --text t1="Slow mornings" --text t2="one bag\nzero rush" --text t3="COME ALONG"
uv run tools/check.py --project demo
uv run tools/edit.py --project demo --do "swap 3" --do "text t1 size=x1.3"
uv run tools/edit.py --project demo --undo
```

`check` does not trust the plan. It finds the cuts and reads the text again from the finished video and reports how many frames each one is off.

`review.py` goes further: it is given two video files, never the plan, and fails an edit whose story jumps about, that holds a shot from another film, or that
covers a head with words.

Tests use only synthetic video with known cuts, tempo, text and effects: `uv run pytest`. One of them measures memory.

Built on [ffmpeg](https://ffmpeg.org), [PySceneDetect](https://www.scenedetect.com), [librosa](https://librosa.org), [OpenCV](https://opencv.org),
[RapidOCR](https://github.com/RapidAI/RapidOCR), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [yt-dlp](https://github.com/yt-dlp/yt-dlp).

The picture models are downloaded by setup and checked against known fingerprints; none are in this repository.

| Model | Used for | Licence | Size |
|---|---|---|---|
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) ([ONNX by Acly](https://huggingface.co/Acly/MobileSAM)) | outlines of things and people | MIT | 45 MB |
| [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) | what is in front of what | Apache-2.0 | 27 MB |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX) | finding people | Apache-2.0 | 36 MB |
| [CLIP ViT-B/32](https://github.com/openai/CLIP) ([ONNX by Xenova](https://huggingface.co/Xenova/clip-vit-base-patch32)) | what a shot is about | MIT | 156 MB |

## Licence

MIT, see [LICENSE](LICENSE). The fonts in `assets/fonts` are under the SIL Open Font License, included beside them.
