"""
Run a YOLOX detector over a welding-camera video. Works with:
  * the one-class weld-pool model  (num_classes = 1), and
  * the two-class pool + arc-splatter model (num_classes = 2).
The number of classes comes from the experiment file, so use a MATCHED pair of
--exp-file and --weights (a one-class checkpoint will not load into a two-class model).

Usage:
    python detect_weld_pool.py --video clip.mp4 \
        --weights models/best_ckpt.pth --exp-file weld_pool_splatter_exp.py \
        --out annotated.mp4 --csv detections.csv

Outputs:
    annotated.mp4       pool = green box, splatter = red box
    detections.csv      one row per box: frame,time_s,class,x1,y1,x2,y2,score
    frame_summary.csv   one row per frame: frame,time_s,n_pool,n_splatter  (name set by --summary)
"""
import argparse
import csv

import cv2
import torch
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess

# The bottom ~50 px of this camera feed is a HUD (voltage / current / WFS / state).
HUD_HEIGHT_PX = 50

CLASS_NAMES = ["weld_pool", "arc_splatter"]
COLORS = [(0, 255, 0), (0, 0, 255)]            # BGR: pool green, splatter red


def load_model(exp_file, weights, device):
    exp = get_exp(exp_file, None)
    model = exp.get_model()
    # weights_only=False: needed on PyTorch >= 2.6 for YOLOX checkpoints. Only load files you trained yourself.
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return exp, model


@torch.no_grad()
def detect(frame, exp, model, device, preproc, thresholds, nms, fp16):
    """Return [(x1, y1, x2, y2, score, class_id), ...] in original pixel coordinates."""
    h, w = frame.shape[:2]
    img, _ = preproc(frame, None, exp.test_size)
    ratio = min(exp.test_size[0] / h, exp.test_size[1] / w)

    x = torch.from_numpy(img).unsqueeze(0).float().to(device)
    if fp16:
        x = x.half()

    out = model(x)
    # Run NMS with the LOWEST threshold, then apply each class's own threshold below.
    # class_agnostic=False -> NMS per class, so a splatter droplet touching the pool box survives.
    out = postprocess(out, exp.num_classes, min(thresholds), nms, class_agnostic=False)[0]
    if out is None:
        return []

    out = out.cpu()
    boxes = out[:, 0:4] / ratio                  # back to original pixel coords
    scores = out[:, 4] * out[:, 5]               # objectness * class score
    classes = out[:, 6].long()                   # class index is the last column

    dets = []
    for b, s, c in zip(boxes, scores, classes):
        c = int(c)
        if s.item() >= thresholds[c]:
            dets.append((*b.tolist(), s.item(), c))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--exp-file", required=True)
    ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--csv", default="detections.csv")
    ap.add_argument("--summary", default="frame_summary.csv")
    ap.add_argument("--conf", type=float, default=0.4, help="threshold for weld_pool")
    ap.add_argument("--conf-splatter", type=float, default=0.25,
                    help="threshold for arc_splatter (tiny objects score lower)")
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true", help="half precision (GPU only)")
    args = ap.parse_args()

    exp, model = load_model(args.exp_file, args.weights, args.device)
    if args.fp16:
        model.half()
    preproc = ValTransform(legacy=False)

    n_cls = exp.num_classes
    thresholds = [args.conf, args.conf_splatter][:n_cls]
    names = CLASS_NAMES[:n_cls]
    print(f"{n_cls} class(es): {names}  thresholds: {thresholds}")

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    with open(args.csv, "w", newline="") as f1, open(args.summary, "w", newline="") as f2:
        det_w, sum_w = csv.writer(f1), csv.writer(f2)
        det_w.writerow(["frame", "time_s", "class", "x1", "y1", "x2", "y2", "score"])
        sum_w.writerow(["frame", "time_s"] + [f"n_{n}" for n in names])

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            roi = frame[: H - HUD_HEIGHT_PX]    # y offset is 0, so boxes need no shifting
            counts = [0] * n_cls
            for x1, y1, x2, y2, s, c in detect(roi, exp, model, args.device,
                                               preproc, thresholds, args.nms, args.fp16):
                counts[c] += 1
                det_w.writerow([idx, f"{idx / fps:.3f}", names[c], f"{x1:.1f}", f"{y1:.1f}",
                                f"{x2:.1f}", f"{y2:.1f}", f"{s:.3f}"])
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 2 if c == 0 else 1)
                if c == 0:                       # label only the pool; splatter boxes are tiny
                    cv2.putText(frame, f"{names[c]} {s:.2f}", (int(x1), max(15, int(y1) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[c], 2)

            sum_w.writerow([idx, f"{idx / fps:.3f}"] + counts)
            writer.write(frame)
            idx += 1
            if idx % 200 == 0:
                print(f"processed {idx} frames")

    cap.release()
    writer.release()
    print(f"Done. Video: {args.out}  Detections: {args.csv}  Per-frame counts: {args.summary}")


if __name__ == "__main__":
    main()