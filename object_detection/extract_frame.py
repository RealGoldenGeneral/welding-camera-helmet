"""
Extract frames from a welding-camera video for labeling / training.

Usage:
    python extract_frames.py --video helmet_view.mp4 --out frames --step 5

Examples:
    # every 5th frame, HUD cropped off (default)
    python extract_frames.py --video helmet_view.mp4 --step 5

    # ~2 frames per second of video instead of a fixed frame step
    python extract_frames.py --video helmet_view.mp4 --fps 2

    # only a time window (seconds), keep the HUD
    python extract_frames.py --video helmet_view.mp4 --step 3 --start 20 --end 90 --hud-height 0

    # drop near-identical frames (e.g. long idle stretches)
    python extract_frames.py --video helmet_view.mp4 --step 2 --min-diff 4
"""
import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="frames", help="output directory")
    ap.add_argument("--step", type=int, default=5, help="keep every Nth frame")
    ap.add_argument("--fps", type=float, default=None,
                    help="target sampling rate in frames/sec (overrides --step)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--hud-height", type=int, default=50,
                    help="pixels to crop from the bottom (HUD overlay); 0 keeps it")
    ap.add_argument("--min-diff", type=float, default=0.0,
                    help="skip a frame if mean abs pixel difference from the last saved "
                         "frame is below this value (0 disables)")
    ap.add_argument("--ext", default="jpg", choices=["jpg", "png"])
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--prefix", default=None, help="filename prefix (default: video name)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    step = max(1, round(fps / args.fps)) if args.fps else max(1, args.step)
    start_f = int(args.start * fps)
    end_f = int(args.end * fps) if args.end is not None else total

    prefix = args.prefix or os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.out, exist_ok=True)

    params = [cv2.IMWRITE_JPEG_QUALITY, args.quality] if args.ext == "jpg" else []
    crop_h = H - args.hud_height

    if start_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    idx, saved, last = start_f, 0, None
    while idx < end_f:
        ok, frame = cap.read()
        if not ok:
            break

        if (idx - start_f) % step == 0:
            img = frame[:crop_h]

            keep = True
            if args.min_diff > 0 and last is not None:
                small = cv2.resize(img, (160, 120)).astype(np.float32)
                keep = float(np.abs(small - last).mean()) >= args.min_diff
            if keep:
                if args.min_diff > 0:
                    last = cv2.resize(img, (160, 120)).astype(np.float32)
                # frame number + timestamp in the name keeps frames traceable to the video
                name = f"{prefix}_f{idx:06d}_t{idx / fps:08.3f}.{args.ext}"
                cv2.imwrite(os.path.join(args.out, name), img, params)
                saved += 1

        idx += 1

    cap.release()
    print(f"Video: {total} frames @ {fps:.2f} fps | step={step} | saved {saved} -> {args.out}/")


if __name__ == "__main__":
    main()