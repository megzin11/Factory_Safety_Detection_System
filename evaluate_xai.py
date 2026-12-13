#!/usr/bin/env python3
"""
XAI faithfulness evaluation: deletion / insertion curves for the Safety Vision Grad-CAM
=======================================================================================
Companion to main.py (Bordeaux semester: XAII - "evaluation metrics computation").

QUESTION ANSWERED
    "Do the pixels a heatmap marks as important actually drive the model's person score?"

METHOD (Petsiuk et al., RISE, BMVC 2018)
    For every selected BREACH frame and every importance map:
      1. Split the (letterboxed) frame into a GxG grid of cells and rank cells by importance.
      2. DELETION : replace the top-k% cells with gray, k = 0..100%, re-run the detector.
                    A faithful map makes the score collapse fast  -> LOWER AUC is better.
      3. INSERTION: start from a blurred frame, restore the top-k% cells, re-run the detector.
                    A faithful map makes the score recover fast   -> HIGHER AUC is better.
    Match by IoU on the intact frame, then hold the raw person index fixed.
    Disconnected, unmatched and empty maps have no AUC. Compare on shared valid frames.

    gradcam_layer15 / 18 / 21 : Grad-CAM from those YOLOv8n layers (main.py implementation)
    gradcam_auto              : head-matched Grad-CAM (layer chosen from the winning detection scale)
    box_prior_oracle          : Gaussian blob on the person's box. It "knows" where the person is
                                without looking at the model, so it is the bar a real
                                explanation should clear or approach.
    random                    : random cell order (averaged over several seeds). Anything not
                                clearly better than this is not informative.

LOCATION METRIC (Grad-CAM rows only)
    heat_in_box  = share of the heatmap's total mass lying inside the breaching person's box.
    box_area_frac = share of the frame that box covers (what a perfectly uniform map would give).
    heat_in_box / box_area_frac > 1 means the map concentrates on the person more than chance.

OUTPUTS (in --outdir)
    xai_eval_per_frame.csv, xai_eval_summary.csv, xai_eval_curves.csv

USAGE
    python evaluate_xai.py --video factory_720.mp4 --zone "x1,y1;x2,y2;..." --mode foot
    (If your pipeline file is still called test.py, add:  --module test
     Renaming it to main.py is cleaner; a module called "test" clashes with a Python stdlib name.)
"""

import argparse
import csv
import importlib
import os
import sys
import time

from protocol import match_anchor, summarize, write_metadata
import cv2
import numpy as np
import torch
from ultralytics import YOLO

GRAY = 114  # same padding value as the YOLO letterbox


# ----------------------------------------------------------------------------
# Geometry helpers: work on the S x S letterboxed canvas, exactly what the net sees
# ----------------------------------------------------------------------------
def letterbox_params(h, w, S):
    r = min(S / h, S / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    return r, (S - nh) // 2, (S - nw) // 2, nh, nw


def to_canvas(img, S, params, fill):
    """Resize `img` (HxW or HxWx3) with the letterbox params and pad to S x S."""
    r, top, left, nh, nw = params
    out = np.full((S, S) + img.shape[2:], fill, dtype=img.dtype)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return out


def auc(x, y):
    """Trapezoidal area under y(x); x in [0,1], so AUC is in [0, ~1]."""
    return float(np.sum((y[1:] + y[:-1]) / 2.0 * np.diff(x)))


def order_from_map(importance, cell_id, counts, n_cells):
    """Cell indices sorted from most to least important (mean importance per cell)."""
    s = np.bincount(cell_id.ravel(), weights=importance.ravel().astype(np.float64),
                    minlength=n_cells) / counts
    return np.argsort(-s, kind="stable")


def box_prior_map(box_c, S):
    """Gaussian blob centred on the person's box: an 'oracle location' baseline."""
    x1, y1, x2, y2 = box_c
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    sx, sy = max((x2 - x1) / 4.0, 1.0), max((y2 - y1) / 4.0, 1.0)
    xs, ys = np.arange(S)[None, :], np.arange(S)[:, None]
    return np.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2)).astype(np.float32)


# ----------------------------------------------------------------------------
# Scoring: person confidence for the breaching person, batched, no gradients
# ----------------------------------------------------------------------------
class PersonScorer:
    def __init__(self, net, device, anchor, person_id, batch):
        self.net, self.device, self.anchor = net, device, anchor
        self.person_id, self.batch = person_id, batch

    @torch.no_grad()
    def __call__(self, imgs_bgr):  # uint8 array (B, S, S, 3)
        outs = []
        for i in range(0, len(imgs_bgr), self.batch):
            chunk = np.ascontiguousarray(imgs_bgr[i:i + self.batch][..., ::-1])  # BGR -> RGB
            x = (torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous()
                 .float().div_(255.0).to(self.device))
            out = self.net(x)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4+nc, anchors)
            outs.append(pred[:, 4 + self.person_id, self.anchor].cpu().numpy())
        return np.concatenate(outs)


def run_curves(scorer, canvas, blurred, cell_id, order, ms, s0):
    """Deletion and insertion curves (score / s0) for one cell ordering."""
    n_cells = len(order)
    rank = np.empty(n_cells, dtype=np.int64)
    rank[order] = np.arange(n_cells)
    rank_img = rank[cell_id]  # per-pixel rank of its cell
    dels, inss = [], []
    for m in ms:
        mask = (rank_img < m)[..., None]
        dels.append(np.where(mask, GRAY, canvas).astype(np.uint8))   # delete: gray out top-m cells
        inss.append(np.where(mask, canvas, blurred))                 # insert: restore top-m cells
    scores = scorer(np.stack(dels + inss))
    n = len(ms)
    x = np.asarray(ms, dtype=np.float64) / n_cells
    y_del, y_ins = scores[:n] / s0, scores[n:] / s0
    return auc(x, y_del), auc(x, y_ins), y_del, y_ins


# ----------------------------------------------------------------------------
# Frame selection: reuse the pipeline's zone logic to find real BREACH frames
# ----------------------------------------------------------------------------
def collect_breach_frames(args, pipe, det, device):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    zone_pts = pipe.parse_zone(args.zone)
    zone_mask = pipe.build_zone_mask(zone_pts, W, H)
    zone_poly = np.array(zone_pts, np.int32)

    picked, last, idx = [], -10 ** 9, -1
    while len(picked) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % args.scan_stride or idx - last < args.min_gap:
            continue
        res = det.predict(frame, imgsz=args.imgsz, conf=args.conf,
                          rect=False, classes=[pipe.PERSON_CLASS_ID], device=device, verbose=False)[0]
        if not len(res.boxes):
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        hits = [(b, c) for b, c in zip(boxes, confs)
                if pipe.person_in_zone(b, zone_mask, zone_poly, args.mode, 1)]
        if hits:
            target = max(hits, key=lambda t: t[1])[0]
            picked.append((idx, frame.copy(), target))
            last = idx
    cap.release()
    return picked


# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    pipe = importlib.import_module(args.module)  # reuse YoloGradCAM, zone logic from main.py
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
    os.makedirs(args.outdir, exist_ok=True)

    S, G = args.imgsz, args.grid
    n_cells = G * G
    layers = [v if v == "auto" else int(v) for v in args.layers.split(",")]
    ys = (np.arange(S) * G) // S
    cell_id = ys[:, None] * G + ys[None, :]            # (S, S) cell index of every pixel
    counts = np.bincount(cell_id.ravel(), minlength=n_cells).astype(np.float64)
    ms = np.unique(np.round(np.linspace(0, n_cells, args.steps + 1)).astype(int))
    rng = np.random.default_rng(args.seed)

    print(f"[eval] scanning {args.video} for up to {args.frames} breach frames ...")
    det = YOLO(args.weights)
    frames = collect_breach_frames(args, pipe, det, device)
    if not frames:
        sys.exit("No breach frames found. Check --zone, --mode (try bbox) and --conf.")
    print(f"[eval] {len(frames)} breach frames: {[f[0] for f in frames]}")

    engines = {l: pipe.YoloGradCAM(args.weights, l, S, device) for l in layers}
    net = engines[layers[0]].net

    rows = []                       # per frame, per method
    curves = {}                     # (method, kind) -> list of curves
    t0 = time.time()
    for k, (fidx, frame, target) in enumerate(frames, 1):
        h, w = frame.shape[:2]
        params = letterbox_params(h, w, S)
        r, top, left = params[0], params[1], params[2]
        canvas = to_canvas(frame, S, params, GRAY)
        blurred = cv2.GaussianBlur(canvas, (0, 0), S / 25.0)
        box_c = (target[0] * r + left, target[1] * r + top, target[2] * r + left, target[3] * r + top)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(canvas[..., ::-1])).permute(2,0,1)
            output = net(x.contiguous().float().div_(255).unsqueeze(0).to(device))
            pred = output[0] if isinstance(output, (tuple, list)) else output
            match = match_anchor(pred[0, :5].cpu().numpy(), box_c,
                                 (left, top, left+params[4], top+params[3]))
        anchor, overlap, s0 = match if match else ("", "", "")
        # box geometry for the location metric and the scale analysis
        bx1, by1 = max(int(round(target[0])), 0), max(int(round(target[1])), 0)
        bx2, by2 = min(int(round(target[2])), w), min(int(round(target[3])), h)
        box_area_frac = round(max(bx2 - bx1, 0) * max(by2 - by1, 0) / float(w * h), 4)
        box_h_net = round(float((target[3] - target[1]) * r), 1)  # person height in network pixels

        def record(method, d_auc="", i_auc="", y_del=None, y_ins=None, status="ok",
                   heat_in_box="", info=None):
            info = info or {}
            rows.append(dict(frame=fidx, method=method, deletion_auc=d_auc, insertion_auc=i_auc,
                             status=status, empty_map=int(status=="empty_map"),
                             heat_in_box=heat_in_box, box_area_frac=box_area_frac,
                             box_height_net_px=box_h_net, winning_scale=info.get("scale", ""),
                             layer_used=info.get("layer", ""), anchor=anchor, match_iou=overlap,
                             intact_score=s0, target_xyxy=" ".join(map(str, target))))
            if status == "ok":
                curves.setdefault((method, "deletion"), []).append(y_del)
                curves.setdefault((method, "insertion"), []).append(y_ins)

        names = {l: "gradcam_auto" if l == "auto" else f"gradcam_layer{l}" for l in layers}
        if match is None or s0 < 0.05:
            for name in [*names.values(), "box_prior_oracle", "random"]:
                record(name, status="no_match" if match is None else "low_score")
            continue
        scorer = PersonScorer(net, device, anchor, pipe.PERSON_CLASS_ID, args.batch)
        for l, name in names.items():
            cam = engines[l](frame, target, match=match)
            info = engines[l].last_info
            if cam is None:
                record(name, status=info["status"], info=info)
                continue
            heat = float(cam[by1:by2, bx1:bx2].sum()) / float(cam.sum())
            order = order_from_map(to_canvas(cam, S, params, 0.0), cell_id, counts, n_cells)
            record(name, *run_curves(scorer, canvas, blurred, cell_id, order, ms, s0),
                   heat_in_box=heat, info=info)

        # --- oracle box prior ---
        order = order_from_map(box_prior_map(box_c, S), cell_id, counts, n_cells)
        record("box_prior_oracle", *run_curves(scorer, canvas, blurred, cell_id, order, ms, s0))

        # --- random baseline, averaged over seeds ---
        res = [run_curves(scorer, canvas, blurred, cell_id, rng.permutation(n_cells), ms, s0)
               for _ in range(args.random_seeds)]
        record("random", float(np.mean([a[0] for a in res])), float(np.mean([a[1] for a in res])),
               np.mean([a[2] for a in res], axis=0), np.mean([a[3] for a in res], axis=0))

        el = time.time() - t0
        print(f"[eval] frame {fidx} done ({k}/{len(frames)}), s0={s0:.2f}, "
              f"elapsed {el:.0f}s, ETA {el / k * (len(frames) - k):.0f}s")

    if not rows:
        sys.exit("No frame could be evaluated.")

    # ---------------- write per-frame CSV ----------------
    p1 = os.path.join(args.outdir, "xai_eval_per_frame.csv")
    with open(p1, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # ---------------- summary ----------------
    summary = summarize(rows)
    p2 = os.path.join(args.outdir, "xai_eval_summary.csv")
    with open(p2, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)

    # ---------------- mean curves (for plotting later) ----------------
    p3 = os.path.join(args.outdir, "xai_eval_curves.csv")
    with open(p3, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "kind", "fraction_of_cells", "mean_score_over_original"])
        for (m, kind), lst in curves.items():
            mean_curve = np.mean(lst, axis=0)
            for frac, v in zip(ms / n_cells, mean_curve):
                wr.writerow([m, kind, round(float(frac), 4), round(float(v), 4)])

    write_metadata(os.path.join(args.outdir, "evaluation.run.json"), args, device,
                   selected_frames=[int(f[0]) for f in frames])
    for row in summary:
        print(row["method"], "valid", row["n_frames"], "/", row["attempted"],
              "ins-del", row["ins_minus_del"] if row["n_frames"] else "unavailable")
    print("Compare methods on shared valid frames. Check coverage before interpreting means.")


def parse_args():
    p = argparse.ArgumentParser(description="Deletion/insertion evaluation of Grad-CAM layers")
    p.add_argument("--video", required=True)
    p.add_argument("--zone", required=True, help='same polygon string as main.py, "x1,y1;x2,y2;..."')
    p.add_argument("--mode", choices=["bbox", "foot"], default="foot")
    p.add_argument("--module", default="main", help="python module holding the pipeline (main, or test)")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--frames", type=int, default=15, help="number of breach frames to evaluate")
    p.add_argument("--scan-stride", type=int, default=5, help="test every Nth frame for a breach")
    p.add_argument("--min-gap", type=int, default=10, help="min frames between selected frames")
    p.add_argument("--grid", type=int, default=16, help="GxG cells used for deletion/insertion")
    p.add_argument("--steps", type=int, default=20, help="points on each curve")
    p.add_argument("--layers", default="15,18,21,auto",
                   help='comma-separated Grad-CAM layers; "auto" = head-matched')
    p.add_argument("--random-seeds", type=int, default=3)
    p.add_argument("--batch", type=int, default=21, help="images per forward pass (lower if RAM is tight)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--outdir", default="runs/eval_v2")
    return p.parse_args()


if __name__ == "__main__":
    main()