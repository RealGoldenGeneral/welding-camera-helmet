"""
Run a YOLOX weld-pool detector over a welding-camera video.

Setup (once):
    pip install torch torchvision opencv-python
    pip install git+https://github.com/Megvii-BaseDetection/YOLOX.git   # or clone + pip install -v -e .

Usage:
    python detect_weld_pool.py \
        --video helmet_view.mp4 \
        --weights weld_pool_best_ckpt.pth \
        --exp-file weld_pool_exp.py \
        --out annotated.mp4 --csv detections.csv
"""
import argparse
import csv

import cv2
import torch
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess

# The bottom ~50 px of this camera feed is a HUD (voltage / current / WFS / state).
# Crop it off so the model never sees it, and so it can't leak "ARC ON" text as a cue.
HUD_HEIGHT_PX = 50


def load_model(exp_file, weights, device):
    exp = get_exp(exp_file, None)
    model = exp.get_model()
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return exp, model


@torch.no_grad()
def detect(frame, exp, model, device, preproc, conf, nms, fp16):
    h, w = frame.shape[:2]
    img, _ = preproc(frame, None, exp.test_size)
    ratio = min(exp.test_size[0] / h, exp.test_size[1] / w)

    x = torch.from_numpy(img).unsqueeze(0).float().to(device)
    if fp16:
        x = x.half()

    out = model(x)
    out = postprocess(out, exp.num_classes, conf, nms, class_agnostic=True)[0]
    if out is None:
        return []

    out = out.cpu()
    boxes = out[:, 0:4] / ratio                 # back to original pixel coords
    scores = out[:, 4] * out[:, 5]              # objectness * class score
    return [(*b.tolist(), s.item()) for b, s in zip(boxes, scores)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exp-file", required=True)
    ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--csv", default="detections.csv")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true", help="half precision (GPU only)")
    args = ap.parse_args()

    exp, model = load_model(args.exp_file, args.weights, args.device)
    if args.fp16:
        model.half()
    preproc = ValTransform(legacy=False)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    with open(args.csv, "w", newline="") as f:
        csv_w = csv.writer(f)
        csv_w.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "score"])

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            roi = frame[: H - HUD_HEIGHT_PX]    # y offset is 0, so boxes need no shifting
            for x1, y1, x2, y2, s in detect(roi, exp, model, args.device,
                                            preproc, args.conf, args.nms, args.fp16):
                csv_w.writerow([idx, f"{idx / fps:.3f}", f"{x1:.1f}", f"{y1:.1f}",
                                f"{x2:.1f}", f"{y2:.1f}", f"{s:.3f}"])
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"weld pool {s:.2f}", (int(x1), max(15, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            writer.write(frame)
            idx += 1
            if idx % 200 == 0:
                print(f"processed {idx} frames")

    cap.release()
    writer.release()
    print(f"Done. Video: {args.out}  Detections: {args.csv}")


if __name__ == "__main__":
    main()
