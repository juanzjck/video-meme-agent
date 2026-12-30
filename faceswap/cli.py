"""faceswap CLI.

Flow:
  1. split   video  -> work/frames/*.png
  2. faces   (optional) list the distinct people in the video -> work/people/person_N.jpg
  3. swap    frames + source face images -> work/swapped/*.png
  4. merge   swapped frames + original audio -> output.mp4

`faceswap run` does all steps in one go. `faceswap ui` opens a web UI for the same steps.
`faceswap run VIDEO --mode body --source PERSON.jpg` replaces the whole person instead
(Wan 2.2 Animate on Replicate) and keeps the original audio. For several people:
  faceswap bodies VIDEO                                  -> work/bodies/body_N.jpg
  faceswap run VIDEO --mode body --pair 0=a.jpg 1=b.jpg
"""
import argparse
import json
import shutil
from pathlib import Path

from . import video


def _work(args) -> Path:
    return Path(args.work).expanduser().resolve()


def _save_meta(work: Path, meta: dict) -> None:
    (work / "meta.json").write_text(json.dumps(meta, indent=2))


def _load_meta(work: Path) -> dict:
    p = work / "meta.json"
    if not p.exists():
        raise SystemExit(f"{p} missing - run `faceswap split` first.")
    return json.loads(p.read_text())


def _parse_pairs(swapper, pairs: list[str]):
    from .swapper import Pair
    result = []
    for spec in pairs or []:
        if "=" not in spec:
            raise SystemExit(f"--pair must look like TARGET.jpg=SOURCE.jpg, got: {spec}")
        target, source = (Path(s).expanduser() for s in spec.split("=", 1))
        result.append(Pair(
            target_embedding=swapper.single_face(target).normed_embedding,
            source_face=swapper.single_face(source),
            label=f"{target.name} -> {source.name}",
        ))
        print(f"  pair: {result[-1].label}")
    return result


# ---------------- commands ----------------
def cmd_split(args) -> None:
    work = _work(args)
    src = Path(args.video).expanduser().resolve()
    info = video.split_frames(src, work / "frames")
    info["video"] = str(src)
    _save_meta(work, info)
    print(f"Split {info['frames']} frames @ {info['fps']} fps ({info['width']}x{info['height']}), "
          f"audio: {'yes' if info['has_audio'] else 'no'} -> {work / 'frames'}")


def cmd_faces(args) -> None:
    from .swapper import FaceSwapper
    work = _work(args)
    _load_meta(work)
    frames = sorted((work / "frames").glob("*.png"))
    swapper = FaceSwapper(det_size=args.det_size)
    saved = swapper.scan_people(frames, work / "people", every=args.every)
    print(f"\n{len(saved)} people found in {work / 'people'}. Use them as targets, e.g.:")
    for p in saved[:3]:
        print(f"  --pair {p}=/path/to/new_face.jpg")


def cmd_swap(args) -> None:
    from .swapper import FaceSwapper
    work = _work(args)
    _load_meta(work)
    if not args.source and not args.pair:
        raise SystemExit("Give --source face image(s) and/or --pair TARGET=SOURCE.")
    swapper = FaceSwapper(det_size=args.det_size)
    sources = [swapper.single_face(Path(s).expanduser()) for s in sorted(args.source or [])]
    pairs = _parse_pairs(swapper, args.pair)
    out = work / "swapped"
    if args.fresh and out.exists():
        shutil.rmtree(out)
    n = swapper.swap_dir(work / "frames", out, sources, pairs, threshold=args.threshold)
    print(f"Swapped {n} frames -> {out}")


def cmd_merge(args) -> None:
    work = _work(args)
    meta = _load_meta(work)
    output = Path(args.output).expanduser().resolve()
    video.merge_frames(work / "swapped", Path(meta["video"]), output, fps=meta["fps"], crf=args.crf)
    print(f"Done: {output}")


def cmd_bodies(args) -> None:
    from .body import detect_bodies
    work = _work(args)
    src = Path(args.video).expanduser().resolve()
    bodies = detect_bodies(src, work / "bodies", min_share=args.min_share)
    print(f"\n{len(bodies)} people found in {work / 'bodies'}. Replace them with, e.g.:")
    pairs = " ".join(f"{b['id']}=/path/to/person_{chr(97 + b['id'])}.jpg" for b in bodies[:3])
    print(f"  faceswap --work {work} run \"{src}\" --mode body --pair {pairs}")


def cmd_run_body(args) -> None:
    from .body import body_index, replace_bodies, replace_body
    src = Path(args.video).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    video.probe(src)  # validates the input before uploading
    work = _work(args)
    work.mkdir(parents=True, exist_ok=True)
    if args.pair:
        pairs = []
        for spec in args.pair:
            if "=" not in spec:
                raise SystemExit(f"--pair must look like N=PHOTO.jpg, got: {spec}")
            target, photo = spec.split("=", 1)
            pairs.append((body_index(target), Path(photo).expanduser().resolve()))
        replace_bodies(src, pairs, work, output, resolution=args.resolution, seed=args.seed)
        if not args.keep:  # keep bodies/ so the same mapping can be re-run
            for f in work.glob("*.mp4"):
                f.unlink()
    else:
        if not args.source or len(args.source) != 1:
            raise SystemExit("--mode body needs one --source photo, or --pair N=PHOTO for several people "
                             "(run `faceswap bodies VIDEO` first to see who is N).")
        raw = replace_body(src, Path(args.source[0]).expanduser().resolve(), work / "body_raw.mp4",
                           resolution=args.resolution, seed=args.seed)
        video.add_audio(raw, src, output)
        if not args.keep:
            shutil.rmtree(work)
    print(f"Done: {output}")


def cmd_ui(args) -> None:
    from .server import serve
    serve(args.jobs, host=args.host, port=args.port)


def cmd_run(args) -> None:
    if args.mode == "body":
        return cmd_run_body(args)
    cmd_split(args)
    args.fresh = True
    cmd_swap(args)
    cmd_merge(args)
    if not args.keep:
        shutil.rmtree(_work(args))


# ---------------- parser ----------------
def _add_swap_opts(p) -> None:
    p.add_argument("--source", "-s", nargs="+",
                   help="New face image(s). One image = replace every face. "
                        "Several = assigned left-to-right per frame (use --pair for stable mapping).")
    p.add_argument("--pair", "-p", nargs="+", metavar="TARGET=SOURCE",
                   help="Map a person in the video (photo of them, e.g. work/people/person_0.jpg) "
                        "to a new face. Unmatched faces are left as-is.")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="Similarity needed for --pair matching (default 0.35).")
    p.add_argument("--fresh", action="store_true", help="Discard previously swapped frames.")


def main() -> None:
    ap = argparse.ArgumentParser(prog="faceswap", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", "-w", default="work", help="Working directory (default ./work).")
    ap.add_argument("--det-size", type=int, default=640, help="Face detector input size.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split", help="1. Split video into frames.")
    p.add_argument("video")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("faces", help="2. (optional) Find distinct people in the video.")
    p.add_argument("--every", type=int, default=10, help="Sample every Nth frame.")
    p.set_defaults(func=cmd_faces)

    p = sub.add_parser("bodies", help="(body mode) Find and number the people in the video.")
    p.add_argument("video")
    p.add_argument("--min-share", type=float, default=0.1,
                   help="Ignore people visible in less than this share of frames (default 0.1).")
    p.set_defaults(func=cmd_bodies)

    p = sub.add_parser("swap", help="3. Swap faces in every frame.")
    _add_swap_opts(p)
    p.set_defaults(func=cmd_swap)

    p = sub.add_parser("merge", help="4. Rebuild video with original audio.")
    p.add_argument("--output", "-o", default="output.mp4")
    p.add_argument("--crf", type=int, default=18, help="x264 quality (lower = better).")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("run", help="All steps: split -> swap -> merge (or full-body replace).")
    p.add_argument("video")
    p.add_argument("--mode", choices=["face", "body"], default="face",
                   help="face = swap faces locally; body = replace the whole person via Replicate "
                        "(Wan 2.2 Animate, needs REPLICATE_API_TOKEN).")
    p.add_argument("--resolution", choices=["720", "480"], default="720", help="Body mode resolution.")
    p.add_argument("--seed", type=int, help="Body mode random seed.")
    _add_swap_opts(p)
    p.add_argument("--output", "-o", default="output.mp4")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--keep", action="store_true", help="Keep the work directory.")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("ui", help="Open the step-by-step web UI.")
    p.add_argument("--jobs", default="jobs", help="Folder that holds the UI's jobs (default ./jobs).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.set_defaults(func=cmd_ui)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
