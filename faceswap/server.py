"""Local web UI for the step-by-step flow: split -> faces -> pick new faces -> swap -> merge.

Every job is a folder under the jobs dir laid out exactly like a CLI `--work` dir, so a job started
here can be finished with the CLI and the other way round:
  JOB/input.mp4  JOB/meta.json  JOB/frames/  JOB/people/  JOB/sources/  JOB/swapped/  JOB/output.mp4
`sources/person_N.*` is the new face for `people/person_N.jpg`; `sources/all.*` replaces every face.

Run with `faceswap ui` and open http://127.0.0.1:7860
"""
import json
import re
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from . import video

UI_FILE = Path(__file__).resolve().parent / "ui.html"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}

app = FastAPI(title="faceswap")
JOBS: Path = Path("jobs").resolve()


# ---------------- background tasks ----------------
class Task:
    def __init__(self, name: str):
        self.name = name
        self.done = 0
        self.total = 0
        self.count = None  # optional callable giving live progress (e.g. frames written by ffmpeg)
        self.error = None
        self.running = True
        self.started = time.time()

    def progress(self, done: int, total: int) -> None:
        self.done, self.total = done, total

    def as_dict(self) -> dict:
        done = self.count() if (self.count and self.running) else self.done
        return {"name": self.name, "done": done, "total": self.total, "error": self.error,
                "running": self.running, "elapsed": round(time.time() - self.started, 1)}


TASKS: dict[str, Task] = {}
MODEL_LOCK = threading.Lock()  # one heavy job on the face models at a time
_swappers: dict[int, object] = {}
_face_cache: dict[tuple, object] = {}


def _swapper(det_size: int):
    from .swapper import FaceSwapper
    if det_size not in _swappers:
        _swappers[det_size] = FaceSwapper(det_size=det_size)
    return _swappers[det_size]


def _face(sw, path: Path):
    key = (id(sw), str(path), path.stat().st_mtime)
    if key not in _face_cache:
        _face_cache[key] = sw.single_face(path)
    return _face_cache[key]


def _start(job_id: str, name: str, fn, *args) -> Task:
    current = TASKS.get(job_id)
    if current and current.running:
        raise HTTPException(409, f"Still running: {current.name}. Wait for it to finish.")
    task = TASKS[job_id] = Task(name)

    def run():
        try:
            fn(task, *args)
        except BaseException as e:  # library code reports problems with SystemExit
            traceback.print_exc()
            task.error = str(e) or e.__class__.__name__
        finally:
            task.running = False

    threading.Thread(target=run, daemon=True).start()
    return task


# ---------------- job folders ----------------
def _job(job_id: str) -> Path:
    if not re.fullmatch(r"[\w.-]+", job_id):
        raise HTTPException(400, "Bad job id")
    work = JOBS / job_id
    if not work.is_dir():
        raise HTTPException(404, f"No job {job_id}")
    return work


def _meta(work: Path) -> dict | None:
    p = work / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _source(work: Path, slot: str) -> Path | None:
    return next((p for p in sorted((work / "sources").glob(f"{slot}.*")) if p.suffix.lower() in IMAGE_EXTS), None)


def _people(work: Path) -> list[str]:
    people = (work / "people").glob("person_*.jpg")
    return sorted((p.stem for p in people), key=lambda s: int(s.split("_")[1]))


def _count(d: Path) -> int:
    return sum(1 for _ in d.glob("*.png")) if d.is_dir() else 0


def _status(work: Path) -> dict:
    meta = _meta(work)
    people = _people(work)
    task = TASKS.get(work.name)
    v = _version(work)
    return {
        "id": work.name,
        "meta": meta,
        "video": _input(work).name if _input(work) else None,
        "frames": _count(work / "frames"),
        "people": [{"id": p, "image": f"people/{p}.jpg?v={v}",
                    "source": _url(work, _source(work, p))} for p in people],
        "all_source": _url(work, _source(work, "all")),
        "scanned": (work / "people").is_dir(),
        "swapped": _count(work / "swapped"),
        "output": f"output.mp4?v={v}" if (work / "output.mp4").exists() else None,
        "task": task.as_dict() if task else None,
    }


def _version(work: Path) -> int:
    return int(max((p.stat().st_mtime for p in work.iterdir()), default=0))


def _url(work: Path, p: Path | None) -> str | None:
    return f"{p.relative_to(work)}?v={int(p.stat().st_mtime)}" if p else None


def _input(work: Path) -> Path | None:
    meta = _meta(work)
    if meta and Path(meta["video"]).exists():
        return Path(meta["video"])
    return next((p for p in sorted(work.glob("input.*")) if p.suffix.lower() in VIDEO_EXTS), None)


def _pairs_and_sources(sw, work: Path):
    from .swapper import Pair
    pairs = []
    for p in _people(work):
        src = _source(work, p)
        if src:
            pairs.append(Pair(_face(sw, work / "people" / f"{p}.jpg").normed_embedding,
                              _face(sw, src), f"{p} -> {src.name}"))
    all_src = _source(work, "all")
    sources = [_face(sw, all_src)] if all_src and not pairs else []
    if not pairs and not sources:
        raise HTTPException(400, "Pick at least one new face first.")
    return pairs, sources


# ---------------- steps ----------------
def _do_split(task: Task, work: Path, src: Path) -> None:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True).stdout.strip()
    info = video.probe(src)
    task.total = int(float(out or 0) * info["fps_float"]) or 0
    task.count = lambda: _count(work / "frames")
    for d in ("people", "swapped"):
        shutil.rmtree(work / d, ignore_errors=True)
    (work / "output.mp4").unlink(missing_ok=True)
    meta = video.split_frames(src, work / "frames")
    meta["video"] = str(src)
    task.done = task.total = meta["frames"]
    (work / "meta.json").write_text(json.dumps(meta, indent=2))


def _do_faces(task: Task, work: Path, every: int, det_size: int) -> None:
    with MODEL_LOCK:
        sw = _swapper(det_size)
        frames = sorted((work / "frames").glob("*.png"))
        sw.scan_people(frames, work / "people", every=every, progress=task.progress)
    task.done = task.total
    # Old picks may now point at a different person.
    for p in (work / "sources").glob("person_*"):
        p.unlink()


def _do_swap(task: Task, work: Path, threshold: float, det_size: int, resume: bool) -> None:
    with MODEL_LOCK:
        sw = _swapper(det_size)
        pairs, sources = _pairs_and_sources(sw, work)
        out = work / "swapped"
        if not resume:
            shutil.rmtree(out, ignore_errors=True)
        (work / "output.mp4").unlink(missing_ok=True)
        sw.swap_dir(work / "frames", out, sources, pairs, threshold=threshold, progress=task.progress)
    task.done = task.total


def _do_merge(task: Task, work: Path, crf: int) -> None:
    meta = _meta(work)
    task.total = meta["frames"]
    tmp = work / "output.part.mp4"
    video.merge_frames(work / "swapped", Path(meta["video"]), tmp, fps=meta["fps"], crf=crf)
    tmp.replace(work / "output.mp4")
    task.done = task.total


# ---------------- API ----------------
class FacesReq(BaseModel):
    every: int = 10
    det_size: int = 640


class SwapReq(BaseModel):
    threshold: float = 0.35
    det_size: int = 640
    resume: bool = False


class PreviewReq(BaseModel):
    frame: int = 1
    threshold: float = 0.35
    det_size: int = 640


class MergeReq(BaseModel):
    crf: int = 18


@app.get("/", response_class=HTMLResponse)
def index():
    return UI_FILE.read_text()


@app.get("/api/jobs")
def list_jobs():
    JOBS.mkdir(parents=True, exist_ok=True)
    jobs = [d for d in JOBS.iterdir() if d.is_dir() and ((d / "meta.json").exists() or _input(d))]
    jobs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return [{"id": d.name, "video": (_input(d).name if _input(d) else None)} for d in jobs]


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"Pick a video file ({', '.join(sorted(VIDEO_EXTS))}).")
    stem = re.sub(r"[^\w-]+", "-", Path(file.filename).stem).strip("-")[:40] or "video"
    work = JOBS / f"{stem}-{time.strftime('%m%d-%H%M%S')}"
    work.mkdir(parents=True)
    src = work / f"input{ext}"
    with src.open("wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    _start(work.name, "split", _do_split, work, src)
    return _status(work)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _status(_job(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    work = _job(job_id)
    task = TASKS.get(job_id)
    if task and task.running:
        raise HTTPException(409, "Wait for the current step to finish before deleting.")
    shutil.rmtree(work)
    TASKS.pop(job_id, None)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/split")
def split(job_id: str):
    work = _job(job_id)
    src = _input(work)
    if not src:
        raise HTTPException(400, "This job has no video.")
    _start(job_id, "split", _do_split, work, src)
    return _status(work)


@app.post("/api/jobs/{job_id}/faces")
def faces(job_id: str, req: FacesReq):
    work = _job(job_id)
    if not _meta(work):
        raise HTTPException(400, "Split the video first.")
    _start(job_id, "faces", _do_faces, work, max(1, req.every), req.det_size)
    return _status(work)


@app.post("/api/jobs/{job_id}/sources/{slot}")
async def set_source(job_id: str, slot: str, file: UploadFile = File(...)):
    work = _job(job_id)
    if slot != "all" and slot not in _people(work):
        raise HTTPException(404, f"No {slot} in this job.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(400, "Pick a photo (jpg, png or webp).")
    _clear_source(work, slot)
    dest = work / "sources" / f"{slot}{ext}"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(await file.read())
    if cv2.imread(str(dest)) is None:
        dest.unlink()
        raise HTTPException(400, "That file isn't a readable image.")
    return _status(work)


@app.delete("/api/jobs/{job_id}/sources/{slot}")
def clear_source(job_id: str, slot: str):
    work = _job(job_id)
    _clear_source(work, slot)
    return _status(work)


def _clear_source(work: Path, slot: str) -> None:
    for p in (work / "sources").glob(f"{slot}.*"):
        p.unlink()


@app.post("/api/jobs/{job_id}/preview")
def preview(job_id: str, req: PreviewReq):
    """Swap one frame with the current picks and return it as JPEG (nothing is saved)."""
    from .swapper import read_image
    work = _job(job_id)
    frame = work / "frames" / f"{req.frame:08d}.png"
    if not frame.exists():
        raise HTTPException(404, f"No frame {req.frame}")
    if not MODEL_LOCK.acquire(timeout=1):
        raise HTTPException(409, "Busy with another step. Try the preview again when it finishes.")
    try:
        sw = _swapper(req.det_size)
        pairs, sources = _pairs_and_sources(sw, work)
        img = sw.swap_frame(read_image(frame), sources, pairs, req.threshold)
    except SystemExit as e:
        raise HTTPException(400, str(e))
    finally:
        MODEL_LOCK.release()
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/swap")
def swap(job_id: str, req: SwapReq):
    work = _job(job_id)
    if not _meta(work):
        raise HTTPException(400, "Split the video first.")
    if not (_source(work, "all") or any(_source(work, p) for p in _people(work))):
        raise HTTPException(400, "Pick at least one new face first.")
    _start(job_id, "swap", _do_swap, work, req.threshold, req.det_size, req.resume)
    return _status(work)


@app.post("/api/jobs/{job_id}/merge")
def merge(job_id: str, req: MergeReq):
    work = _job(job_id)
    meta = _meta(work)
    if not meta or _count(work / "swapped") < meta["frames"]:
        raise HTTPException(400, "Swap every frame before making the video.")
    _start(job_id, "merge", _do_merge, work, req.crf)
    return _status(work)


@app.get("/api/jobs/{job_id}/frame/{n}")
def frame(job_id: str, n: int, kind: str = "frames", w: int = 0):
    """A frame as JPEG. kind = frames (original) or swapped; w = optional width to scale down to."""
    work = _job(job_id)
    if kind not in ("frames", "swapped"):
        raise HTTPException(400, "kind must be frames or swapped")
    p = work / kind / f"{n:08d}.png"
    if not p.exists():
        raise HTTPException(404, "No such frame")
    img = cv2.imread(str(p))
    if w and img.shape[1] > w:
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(),
                    media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.get("/files/{job_id}/{path:path}")
def files(job_id: str, path: str):
    work = _job(job_id)
    p = (work / path).resolve()
    if work not in p.parents or not p.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(p)


def serve(jobs_dir: str = "jobs", host: str = "127.0.0.1", port: int = 7860) -> None:
    import uvicorn
    global JOBS
    JOBS = Path(jobs_dir).expanduser().resolve()
    JOBS.mkdir(parents=True, exist_ok=True)
    print(f"Jobs in {JOBS}\nOpen http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
