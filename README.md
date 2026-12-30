# face-swap-agent

Make a copy of a video with one or more faces replaced.

```
video ──split──▶ frames/*.png ──swap(new face images)──▶ swapped/*.png ──merge(+original audio)──▶ output.mp4
```

Uses ffmpeg, InsightFace `buffalo_l` (detection + face identity) and `inswapper_128.onnx` (the swap).
The models download automatically on first run (~500 MB).

> Use only with videos and faces you have the right to use. Don't make deceptive or non-consensual content.

## Setup
```bash
brew install ffmpeg
uv sync
```

## Web UI (step by step)
```bash
uv run faceswap ui                 # open http://127.0.0.1:7860
```
Drop a video, then go through the steps: split into frames → find people → pick a new face for each
person (preview any frame before committing) → swap all frames → make the video and download it.
Jobs are saved in `./jobs/<name>/` with the same layout as `--work`, so you can switch between UI and CLI.
To open the old `job/` folder in the UI: `uv run faceswap ui --jobs .`

## Usage
All in one step, replacing every face with one new face:
```bash
uv run faceswap run input.mp4 --source new_face.jpg -o output.mp4
```
```bash
uv run faceswap run ./examples/gay.mp4 --source ./examples/geo2.png -o gay1.mp4
```
Step by step, choosing a different new face for each person:
```bash
uv run faceswap --work job split input.mp4            # 1. video -> frames
uv run faceswap --work job faces                      # 2. job/people/person_N.jpg = each person found
uv run faceswap --work job swap \
    --pair job/people/person_0.jpg=alice.jpg \
           job/people/person_1.jpg=bob.jpg            # 3. swap; people without a pair stay the same
uv run faceswap --work job merge -o output.mp4        # 4. frames + original audio -> video
```
uv run faceswap --work job swap \
    --pair job/people/person_0.jpg=./examples/guy2.jpeg \
           job/people/person_1.jpg=./examples/guy1.png  \
           job/people/person_2.jpg=./examples/geo.png 
If several `--source` images are given without `--pair`, they are assigned to faces left to right in each frame.

If some faces are missed, add `--det-size 960` before the subcommand, or lower `--threshold` for `--pair`.
`swap` picks up where it left off if interrupted. Pass `--fresh` to start over.

## Full-body replacement
Replace the whole person (body, clothes, hair) with the one in a photo, keeping the original motion,
background and audio. Runs Wan 2.2 Animate on [Replicate](https://replicate.com/wan-video/wan-2.2-animate-replace)
(paid per run; the video and photo are uploaded there).
```bash
export REPLICATE_API_TOKEN=r8_...        # https://replicate.com/account/api-tokens
faceswap run input.mp4 --mode body --source person.jpg -o output.mp4
```
Use a full-body photo of the new person; `--resolution 480` for a cheaper draft.

Several people (one Replicate run per person, all in parallel):
```bash
faceswap --work job bodies input.mp4                   # job/bodies/body_N.jpg = each person found
faceswap --work job run input.mp4 --mode body --pair 0=alice.jpg 1=bob.jpg -o output.mp4
```
Each person is cut out in a box around where they move, replaced, and pasted back with soft edges.
People without a pair stay the same. Works best when people don't overlap much.

## Claude Code agent
`.claude/agents/face-swap.md` defines a `face-swap` subagent that runs this flow for you. Open Claude Code in
this folder and say something like *"use face-swap on ~/Movies/clip.mp4 with ~/Pictures/me.jpg"*.
