"""Face detection, identity matching and swapping (InsightFace buffalo_l + inswapper_128)."""
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model
from tqdm import tqdm

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"
SWAPPER_URLS = [
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx",
]


def _providers() -> list[str]:
    available = onnxruntime.get_available_providers()
    preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in available] or ["CPUExecutionProvider"]


def ensure_swapper_model() -> Path:
    if not SWAPPER_PATH.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading swap model to {SWAPPER_PATH} ...")
        tmp = SWAPPER_PATH.with_suffix(".part")
        for url in SWAPPER_URLS:
            try:
                urllib.request.urlretrieve(url, tmp)
                tmp.rename(SWAPPER_PATH)
                break
            except OSError as e:
                print(f"  failed ({e}) - {url}")
        else:
            raise SystemExit(f"Could not download the swap model. Put inswapper_128.onnx in {MODELS_DIR}.")
    return SWAPPER_PATH


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise SystemExit(f"Image not found: {path}")
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


@dataclass
class Pair:
    """Replace faces that look like `target_embedding` with `source_face`."""
    target_embedding: np.ndarray
    source_face: object
    label: str


class FaceSwapper:
    def __init__(self, det_size: int = 640):
        providers = _providers()
        # Detection/recognition run on CPU: CoreML is flaky with the dynamic-shape detector.
        self.analyzer = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                                     allowed_modules=["detection", "recognition"])
        self.analyzer.prepare(ctx_id=0, det_size=(det_size, det_size))
        self.providers = providers
        self._swapper = None

    @property
    def swapper(self):
        if self._swapper is None:
            self._swapper = get_model(str(ensure_swapper_model()), providers=self.providers)
        return self._swapper

    # ---------- faces ----------
    def detect(self, img: np.ndarray) -> list:
        return sorted(self.analyzer.get(img), key=lambda f: f.bbox[0])  # left -> right

    def single_face(self, path: Path):
        faces = self.detect(read_image(path))
        if not faces:
            raise SystemExit(f"No face found in {path}")
        # Biggest face if the photo has several people.
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    # ---------- scan: find the distinct people in a video ----------
    def scan_people(self, frame_paths: list[Path], out_dir: Path, every: int = 10,
                    threshold: float = 0.45, progress=None) -> list[Path]:
        """Cluster faces from sampled frames into people; save one crop per person."""
        people: list[dict] = []
        sampled = frame_paths[::every]
        for n, path in enumerate(tqdm(sampled, desc="Scanning faces")):
            if progress:
                progress(n, len(sampled))
            img = read_image(path)
            for face in self.detect(img):
                emb = face.normed_embedding
                best = max(people, key=lambda p: _cos(p["emb"], emb), default=None)
                if best is not None and _cos(best["emb"], emb) >= threshold:
                    best["count"] += 1
                    best["emb"] = best["emb"] + (emb - best["emb"]) / best["count"]
                    area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
                    if area > best["area"]:
                        best.update(area=area, crop=_crop(img, face.bbox))
                else:
                    area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
                    people.append({"emb": emb, "count": 1, "area": area, "crop": _crop(img, face.bbox)})

        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("person_*.jpg"):
            old.unlink()
        people.sort(key=lambda p: -p["count"])
        saved = []
        for i, p in enumerate(people):
            dest = out_dir / f"person_{i}.jpg"
            cv2.imwrite(str(dest), p["crop"])
            saved.append(dest)
            print(f"  {dest.name}: seen in {p['count']} sampled frames")
        return saved

    # ---------- swap ----------
    def swap_frame(self, img: np.ndarray, sources: list, pairs: list[Pair],
                   threshold: float) -> np.ndarray:
        faces = self.detect(img)
        if not faces:
            return img
        out = img
        if pairs:
            for face in faces:
                scored = [(p, _cos(p.target_embedding, face.normed_embedding)) for p in pairs]
                pair, score = max(scored, key=lambda x: x[1])
                if score >= threshold:
                    out = self.swapper.get(out, face, pair.source_face, paste_back=True)
        elif len(sources) == 1:
            for face in faces:
                out = self.swapper.get(out, face, sources[0], paste_back=True)
        else:
            # Several sources, no mapping: assign left-to-right, extra faces untouched.
            for face, src in zip(faces, sources):
                out = self.swapper.get(out, face, src, paste_back=True)
        return out

    def swap_dir(self, frames_dir: Path, out_dir: Path, sources: list, pairs: list[Pair],
                 threshold: float = 0.35, progress=None) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = sorted(frames_dir.glob("*.png"))
        for n, path in enumerate(tqdm(frames, desc="Swapping faces")):
            if progress:
                progress(n, len(frames))
            dest = out_dir / path.name
            if dest.exists():  # resume support
                continue
            cv2.imwrite(str(dest), self.swap_frame(read_image(path), sources, pairs, threshold))
        return len(frames)


def _crop(img: np.ndarray, bbox, pad: float = 0.3) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return img[y1:y2, x1:x2].copy()
