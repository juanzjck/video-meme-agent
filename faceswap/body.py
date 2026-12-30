"""Full-body replacement via Wan 2.2 Animate (replace mode) on Replicate.

The model keeps the original motion, background and lighting and redraws one person with the
character from a reference photo. It only replaces one person per run, so for several people we:
  1. track every person locally (YOLO + ByteTrack) -> work/bodies/body_N.jpg + bodies.json
  2. crop a clip around each chosen person and send each crop to Replicate (in parallel)
  3. paste each generated crop back into the original frames with soft edges
"""
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import video as vid

MODEL = "wan-video/wan-2.2-animate-replace"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YOLO_PATH = MODELS_DIR / "yolo11n.pt"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


# ---------------- Replicate ----------------
def _require_token() -> None:
    if not os.environ.get("REPLICATE_API_TOKEN"):
        raise SystemExit("REPLICATE_API_TOKEN is not set. Get one at https://replicate.com/account/api-tokens "
                         "and run: export REPLICATE_API_TOKEN=r8_...")


def _submit(clip: Path, character: Path, resolution: str, seed: int | None, go_fast: bool):
    import replicate
    inputs = {"resolution": resolution, "go_fast": go_fast, "merge_audio": False}
    if seed is not None:
        inputs["seed"] = seed
    with open(clip, "rb") as v, open(character, "rb") as c:
        p = replicate.predictions.create(model=MODEL, input={**inputs, "video": v, "character_image": c})
    print(f"  submitted {clip.name} + {character.name}: https://replicate.com/p/{p.id}")
    return p


def _wait_all(predictions: list, outputs: list[Path]) -> None:
    start = time.time()
    pending = set(range(len(predictions)))
    last = {}
    while pending:
        for i in sorted(pending):
            p = predictions[i]
            p.reload()
            if last.get(i) != p.status:
                print(f"  [{i}] {p.status} ({time.time() - start:.0f}s)")
                last[i] = p.status
            if p.status in ("failed", "canceled"):
                raise SystemExit(f"Replicate prediction {p.id} {p.status}: {p.error}")
            if p.status == "succeeded":
                url = p.output if isinstance(p.output, str) else p.output[0]
                outputs[i].parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(url, outputs[i])
                pending.discard(i)
        if pending:
            time.sleep(5)


def replace_body(video: Path, character: Path, output: Path, resolution: str = "720",
                 seed: int | None = None, go_fast: bool = False) -> Path:
    """Single person: send the whole video, save the generated video (no audio)."""
    _require_token()
    if not character.is_file():
        raise SystemExit(f"File not found: {character}")
    print(f"Uploading to Replicate ({MODEL}) ...")
    _wait_all([_submit(video, character, resolution, seed, go_fast)], [output])
    return output


# ---------------- detection / tracking ----------------
def _yolo():
    if not YOLO_PATH.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading person detector to {YOLO_PATH} ...")
        urllib.request.urlretrieve(YOLO_URL, YOLO_PATH)
    from ultralytics import YOLO
    return YOLO(str(YOLO_PATH))


def detect_bodies(video: Path, out_dir: Path, min_share: float = 0.1) -> list[dict]:
    """Track every person; keep those visible in >= min_share of frames. Saves crops + bodies.json."""
    info = vid.probe(video)
    tracks: dict[int, dict] = {}
    n = 0
    for i, r in enumerate(_yolo().track(str(video), stream=True, persist=True, classes=[0],
                                         tracker="bytetrack.yaml", verbose=False)):
        n = i + 1
        if r.boxes.id is None:
            continue
        for box, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist()):
            x1, y1, x2, y2 = (float(v) for v in box)
            area = (x2 - x1) * (y2 - y1)
            t = tracks.setdefault(tid, {"first": i, "last": i, "count": 0, "area": 0,
                                        "box": [x1, y1, x2, y2], "crop": None})
            t["last"] = i
            t["count"] += 1
            t["box"] = [min(t["box"][0], x1), min(t["box"][1], y1), max(t["box"][2], x2), max(t["box"][3], y2)]
            if area > t["area"]:
                t["area"] = area
                t["crop"] = r.orig_img[int(y1):int(y2), int(x1):int(x2)].copy()
        if i % 50 == 0:
            print(f"  tracked {i} frames, {len(tracks)} people so far", end="\r")
    print()

    kept = sorted((t for t in tracks.values() if t["count"] >= min_share * n), key=lambda t: -t["count"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("body_*.jpg"):
        old.unlink()
    bodies = []
    for idx, t in enumerate(kept):
        path = out_dir / f"body_{idx}.jpg"
        cv2.imwrite(str(path), t["crop"])
        bodies.append({"id": idx, "image": str(path), "first": t["first"], "last": t["last"],
                       "frames": t["count"], "box": t["box"]})
        print(f"  {path.name}: frames {t['first']}-{t['last']} ({t['count']} frames)")
    meta = {"video": str(video), "frames": n, "fps": info["fps"], "width": info["width"],
            "height": info["height"], "bodies": bodies}
    (out_dir / "bodies.json").write_text(json.dumps(meta, indent=2))
    return bodies


def body_index(target: str) -> int:
    """Accept '0', 'body_0' or '.../body_0.jpg'."""
    m = re.search(r"(\d+)$", Path(target).stem)
    if not m:
        raise SystemExit(f"Body target must be a number or body_N.jpg, got: {target}")
    return int(m.group(1))


# ---------------- multi-person replace ----------------
@dataclass
class Job:
    body: int
    photo: Path
    x: int
    y: int
    w: int
    h: int
    first: int
    last: int
    clip: Path
    result: Path


def _window(box, W: int, H: int, pad: float = 0.15):
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(W, int(x2 + px)), min(H, int(y2 + py))
    w, h = (x2 - x1) // 2 * 2, (y2 - y1) // 2 * 2  # even sizes for x264
    return x1, y1, w, h


def replace_bodies(video: Path, pairs: list[tuple[int, Path]], work: Path, output: Path,
                   resolution: str = "720", seed: int | None = None, go_fast: bool = False) -> Path:
    _require_token()
    meta_path = work / "bodies" / "bodies.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing - run `faceswap --work {work} bodies VIDEO` first.")
    meta = json.loads(meta_path.read_text())
    if Path(meta["video"]) != video:
        raise SystemExit(f"bodies.json was made for {meta['video']}, not {video}. Re-run `bodies`.")
    fps = vid.probe(video)["fps_float"]

    jobs = []
    for idx, photo in pairs:
        if idx >= len(meta["bodies"]):
            raise SystemExit(f"No body_{idx}; found {len(meta['bodies'])} people.")
        if not photo.is_file():
            raise SystemExit(f"File not found: {photo}")
        b = meta["bodies"][idx]
        x, y, w, h = _window(b["box"], meta["width"], meta["height"])
        jobs.append(Job(idx, photo, x, y, w, h, b["first"], b["last"],
                        work / f"clip_{idx}.mp4", work / f"result_{idx}.mp4"))

    print("Cutting a clip around each person ...")
    for j in jobs:
        start, dur = j.first / fps, (j.last - j.first + 1) / fps
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.4f}", "-i", str(video),
                        "-t", f"{dur:.4f}", "-vf", f"crop={j.w}:{j.h}:{j.x}:{j.y}", "-an",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(j.clip)], check=True)

    print(f"Sending {len(jobs)} job(s) to Replicate ({MODEL}) ...")
    preds = [_submit(j.clip, j.photo, resolution, seed, go_fast) for j in jobs]
    _wait_all(preds, [j.result for j in jobs])

    print("Pasting results back into the video ...")
    raw = work / "body_raw.mp4"
    _composite(video, jobs, raw, meta["width"], meta["height"], fps, meta["frames"])
    return vid.add_audio(raw, video, output)


class _Reader:
    """Sequential random-ish access to a video's frames (indexes only move forward)."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.idx, self.frame = -1, None

    def get(self, k: int):
        k = min(k, self.n - 1)
        while self.idx < k:
            ok, f = self.cap.read()
            if not ok:
                break
            self.idx, self.frame = self.idx + 1, f
        return self.frame


def _feather(w: int, h: int) -> np.ndarray:
    f = max(4, min(w, h) // 20)
    m = np.zeros((h, w), np.float32)
    m[f:h - f, f:w - f] = 1.0
    k = f * 2 + 1
    return cv2.GaussianBlur(m, (k, k), 0)[..., None]


def _composite(video: Path, jobs: list[Job], out: Path, W: int, H: int, fps: float, total: int) -> None:
    readers = {j.body: _Reader(j.result) for j in jobs}
    masks = {j.body: _feather(j.w, j.h) for j in jobs}
    ramp = 5  # frames of cross-fade where a person enters/leaves
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for j in jobs:
            if not (j.first <= i <= j.last):
                continue
            r = readers[j.body]
            gen = r.get(int(round((i - j.first) / fps * r.fps)))
            if gen is None:
                continue
            gen = cv2.resize(gen, (j.w, j.h), interpolation=cv2.INTER_AREA)
            a = masks[j.body]
            fade_in = 1.0 if j.first == 0 else (i - j.first + 1) / ramp
            fade_out = 1.0 if j.last >= total - 1 else (j.last - i + 1) / ramp
            a = a * min(1.0, fade_in, fade_out)
            region = frame[j.y:j.y + j.h, j.x:j.x + j.w].astype(np.float32)
            frame[j.y:j.y + j.h, j.x:j.x + j.w] = (region * (1 - a) + gen.astype(np.float32) * a).astype(np.uint8)
        enc.stdin.write(frame.tobytes())
        i += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed while writing the composited video.")
