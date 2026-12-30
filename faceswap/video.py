"""ffmpeg helpers: split a video into frames and rebuild it with the original audio."""
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

FRAME_PATTERN = "%08d.png"


def _require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found. Install it (macOS: brew install ffmpeg).")


def probe(video: Path) -> dict:
    """Return fps (as a string fraction), frame size and whether the video has audio."""
    _require_ffmpeg()
    if not video.is_file():
        raise SystemExit(f"Video not found: {video}")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    streams = json.loads(out)["streams"]
    v = next((s for s in streams if s["codec_type"] == "video"), None)
    if v is None:
        raise SystemExit(f"No video stream in {video}")
    fps = v.get("avg_frame_rate") or v.get("r_frame_rate")
    if not fps or fps == "0/0":
        fps = v["r_frame_rate"]
    return {
        "fps": fps,
        "fps_float": float(Fraction(fps)),
        "width": v["width"],
        "height": v["height"],
        "has_audio": any(s["codec_type"] == "audio" for s in streams),
    }


def split_frames(video: Path, frames_dir: Path) -> dict:
    """Step 1: write every frame of `video` to `frames_dir` as PNG (constant frame rate)."""
    info = probe(video)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-stats", "-i", str(video),
         "-fps_mode", "cfr", "-r", info["fps"],
         str(frames_dir / FRAME_PATTERN)],
        check=True,
    )
    info["frames"] = len(list(frames_dir.glob("*.png")))
    return info


def merge_frames(frames_dir: Path, original: Path, output: Path, fps: str | None = None, crf: int = 18) -> Path:
    """Step 4: encode frames into a video and copy the audio track from `original`."""
    info = probe(original)
    fps = fps or info["fps"]
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-stats", "-y",
        "-framerate", fps, "-i", str(frames_dir / FRAME_PATTERN),
        "-i", str(original),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(output),
    ]
    subprocess.run(cmd, check=True)
    return output


def add_audio(video_in: Path, audio_src: Path, output: Path) -> Path:
    """Copy the picture from `video_in` and the audio track from `audio_src` into `output`."""
    _require_ffmpeg()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video_in), "-i", str(audio_src),
         "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", str(output)],
        check=True,
    )
    return output
