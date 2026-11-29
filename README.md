# flair-trainer

A program to help people learn the breakdance move **flair**. The goal: record
your attempt, have the program analyse it, and get suggestions on what to fix.

**Status: early.** So far it tracks your body in a video and draws a skeleton on
it. It does not analyse the move or give suggestions yet.

## Setup

Tested on Windows with Python 3.14, using [uv](https://docs.astral.sh/uv/):

```powershell
uv venv
uv pip install -r requirements.txt
```

## Usage

```powershell
.venv\Scripts\python.exe draw_skeleton.py videos\my_flair.mov
```

This saves a copy of the video, without sound, to
`outputs\my_flair_heavy_video.mp4`. Input can be `.mp4`, `.mov` or another format
OpenCV can read.

The pose model is downloaded into `models\` the first time you use it (about
31 MB for `heavy`). The `videos\`, `outputs\` and `models\` folders are ignored
by git.

The C++ `INFO` and `WARNING` lines printed by MediaPipe can be ignored.

### Options

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--output` | `outputs\<name>_<model>_<mode>.mp4` | Where to save the result |
| `--model` | `heavy` | `lite`, `full` or `heavy`. Heavy is the most accurate and the slowest |
| `--mode` | `video` | `video` tracks the body between frames, `image` detects each frame from scratch |
| `--confidence` | `0.5` | From 0 to 1. Lower accepts shakier detections |

## Reading the output

| On screen | Meaning |
|---|---|
| Orange | The side the model thinks is your left |
| Blue | The side the model thinks is your right |
| Grey lines, hollow joints | Low confidence, the model is mostly guessing |
| `NO POSE` | No body was found in that frame |

The summary printed at the end reports the model's **own confidence**, not
measured accuracy. A frame can count as "pose found" while joints are in the
wrong place, so check the video itself.

## Filming tips

- Keep the camera still.
- Face the camera as you start your flair.
- Keep your whole body in the frame for the entire move, with no one else in it.
- Use good light. Filming at 60 fps should reduce motion blur.
- If the output looks washed out, turn off HDR video in your camera settings.

## Known limitations

Pose models see mostly upright people in training, and flair is fast and partly
inverted. Expect brief moments where the legs are misplaced, left and right swap,
or the pose is lost.

## Roadmap

1. [x] Draw a skeleton on a video
2. [ ] Measure hip height, leg split angle, knee straightness and foot path
3. [ ] Turn the measurements into suggestions
4. [ ] Web page for uploading videos
5. [ ] Phone app (maybe)
