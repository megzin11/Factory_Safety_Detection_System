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
    The score is the best 'person' confidence among anchors whose predicted centre lies inside
    the breaching person's original box (same target as the heatmap), divided by its value on
    the untouched frame, so curves from different frames are comparable (1.0 = unchanged).

COMPARED MAPS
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
    def __init__(self, net, device, box_c, person_id, batch):
        self.net, self.device, self.box_c = net, device, box_c
        self.person_id, self.batch = person_id, batch

    @torch.no_grad()
    def __call__(self, imgs_bgr):  # uint8 array (B, S, S, 3)
        x1, y1, x2, y2 = self.box_c
        outs = []
        for i in range(0, len(imgs_bgr), self.batch):
            chunk = np.ascontiguousarray(imgs_bgr[i:i + self.batch][..., ::-1])  # BGR -> RGB
            x = (torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous()
                 .float().div_(255.0).to(self.device))
            out = self.net(x)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4+nc, anchors)
            cx, cy = pred[:, 0], pred[:, 1]
            inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
            sc = torch.where(inside, pred[:, 4 + self.person_id], torch.zeros_like(cx))
            outs.append(sc.max(dim=1).values.cpu().numpy())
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
                          classes=[pipe.PERSON_CLASS_ID], device=device, verbose=False)[0]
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
        scorer = PersonScorer(net, device, box_c, pipe.PERSON_CLASS_ID, args.batch)

        s0 = float(scorer(canvas[None])[0])
        if s0 < 0.05:
            print(f"[eval] frame {fidx}: score {s0:.3f} too low on the letterboxed frame, skipped")
            continue

        # box geometry for the location metric and the scale analysis
        bx1, by1 = max(int(round(target[0])), 0), max(int(round(target[1])), 0)
        bx2, by2 = min(int(round(target[2])), w), min(int(round(target[3])), h)
        box_area_frac = round(max(bx2 - bx1, 0) * max(by2 - by1, 0) / float(w * h), 4)
        box_h_net = round(float((target[3] - target[1]) * r), 1)  # person height in network pixels

        def record(method, d_auc, i_auc, y_del, y_ins, empty=0, heat_in_box="",
                   winning_scale="", layer_used=""):
            rows.append(dict(frame=fidx, method=method, deletion_auc=d_auc, insertion_auc=i_auc,
                             empty_map=empty, heat_in_box=heat_in_box, box_area_frac=box_area_frac,
                             box_height_net_px=box_h_net, winning_scale=winning_scale,
                             layer_used=layer_used))
            curves.setdefault((method, "deletion"), []).append(y_del)
            curves.setdefault((method, "insertion"), []).append(y_ins)

        # --- Grad-CAM: one engine per fixed layer, plus the head-matched "auto" engine ---
        for l in layers:
            cam = engines[l](frame, target)                      # (h, w) in [0, 1]
            empty = int(cam.max() <= 0)
            info = engines[l].last_info
            total = float(cam.sum())
            heat = round(float(cam[by1:by2, bx1:bx2].sum()) / total, 4) if total > 0 else ""
            name = "gradcam_auto" if l == "auto" else f"gradcam_layer{l}"
            order = order_from_map(to_canvas(cam, S, params, 0.0), cell_id, counts, n_cells)
            record(name, *run_curves(scorer, canvas, blurred, cell_id, order, ms, s0),
                   empty=empty, heat_in_box=heat, winning_scale=info.get("scale", ""),
                   layer_used=info.get("layer", ""))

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
    methods = list(dict.fromkeys(r["method"] for r in rows))
    summary = []
    for m in methods:
        d = np.array([r["deletion_auc"] for r in rows if r["method"] == m])
        i = np.array([r["insertion_auc"] for r in rows if r["method"] == m])
        e = sum(r["empty_map"] for r in rows if r["method"] == m)
        loc = [r for r in rows if r["method"] == m and r["heat_in_box"] != ""]
        heat_m = float(np.mean([r["heat_in_box"] for r in loc])) if loc else ""
        area_m = float(np.mean([r["box_area_frac"] for r in loc])) if loc else ""
        enrich = heat_m / area_m if loc and area_m else ""
        summary.append(dict(method=m, n_frames=len(d),
                            deletion_auc_mean=d.mean(), deletion_auc_std=d.std(ddof=1) if len(d) > 1 else 0.0,
                            insertion_auc_mean=i.mean(), insertion_auc_std=i.std(ddof=1) if len(i) > 1 else 0.0,
                            ins_minus_del=(i - d).mean(), empty_maps=e,
                            heat_in_box_mean=heat_m, box_area_frac_mean=area_m, enrichment=enrich))
    summary.sort(key=lambda s: -s["ins_minus_del"])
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

    print("\n=========== XAI FAITHFULNESS (mean +- std over frames) ===========")
    print(f"{'method':<18}{'deletion AUC (low=good)':<25}{'insertion AUC (high=good)':<27}"
          f"{'ins-del':<9}{'empty':<7}{'heat in box':<13}{'enrichment'}")
    for s_ in summary:
        heat = f"{s_['heat_in_box_mean']:.2f}" if s_["heat_in_box_mean"] != "" else "-"
        enr = f"x{s_['enrichment']:.1f}" if s_["enrichment"] != "" else "-"
        print(f"{s_['method']:<18}"
              + f"{s_['deletion_auc_mean']:.3f} +- {s_['deletion_auc_std']:.3f}".ljust(25)
              + f"{s_['insertion_auc_mean']:.3f} +- {s_['insertion_auc_std']:.3f}".ljust(27)
              + f"{s_['ins_minus_del']:+.3f}".ljust(9) + f"{s_['empty_maps']}".ljust(7)
              + heat.ljust(13) + enr)
    print(f"frames evaluated: {summary[0]['n_frames']}  |  grid {G}x{G}  |  {len(ms) - 1} steps  |  imgsz {S}")
    auto_rows = [r for r in rows if r["method"] == "gradcam_auto"]
    if auto_rows:
        print("head-matched layer choice (winning detection scale -> layer, mean person height in net px):")
        for sc in ("P3", "P4", "P5"):
            sub = [r for r in auto_rows if r["winning_scale"] == sc]
            if sub:
                print(f"  {sc}: {len(sub)} frames, layer {sub[0]['layer_used']}, "
                      f"mean person height {np.mean([r['box_height_net_px'] for r in sub]):.0f}px")
    print(f"files: {p1}, {p2}, {p3}")
    print("Read it as: a map is informative if it beats 'random'; it matches the model well if it")
    print("approaches or beats 'box_prior_oracle'. With ~15 frames from ONE video, differences smaller")
    print("than the std are not evidence. Report mean +- std and the number of frames.")
    print("==================================================================")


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
    p.add_argument("--outdir", default=".")
    return p.parse_args()


if __name__ == "__main__":
    main()