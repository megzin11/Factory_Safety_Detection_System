#!/usr/bin/env python3
"""
Safety Vision MVP  --  fixed-camera exclusion-zone monitoring
=============================================================
Portfolio project for the IPCVAI Erasmus Mundus Master.

Three modules run together on one MP4 file:

  Module 1  Edge inference     YOLOv8-nano + OpenCV, polygon exclusion zone, BREACH state.
            (Madrid semester: low-resource inference, memory/compute bottlenecks)

  Module 2  XAII layer         Grad-CAM taken from the last conv block feeding the YOLO head,
            computed only on BREACH frames and overlaid on the output video.
            (Bordeaux semester: explainable AI for images)

  Module 3  Telemetry          Background thread, 1 Hz, CPU / RAM / GPU -> telemetry_log.csv.
            (Bordeaux semester: AI & sustainability, energy / carbon modelling)

Everything is synchronous and single-process except the telemetry thread, which is
the only place concurrency is genuinely needed (sampling must not depend on frame rate).

Typical usage
-------------
  # 1) Find your zone coordinates (opens a window, click the polygon corners):
  python main.py --video factory.mp4 --pick-zone

  # 2) Or headless: save a frame with a pixel grid and read the coordinates by eye:
  python main.py --video factory.mp4 --preview-zone --zone "420,300;780,300;780,620;420,620"

  # 3) Run the pipeline:
  python main.py --video factory.mp4 --zone "420,300;780,300;780,620;420,620"

  # Low-resource profile (simulates a weak edge box):
  python main.py --video factory.mp4 --zone "..." --imgsz 320 --stride 2 --threads 2 --device cpu
"""

import argparse
import csv
from collections import Counter
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from ultralytics import YOLO

try:
    import GPUtil  # optional: only meaningful with an NVIDIA GPU
except Exception:  # ImportError, or distutils problems on very new Pythons
    GPUtil = None


# ============================================================================
# CONFIGURATION DEFAULTS  (all overridable from the command line)
# ============================================================================

# Exclusion zone in PIXEL coordinates of the ORIGINAL video frame, as (x, y),
# x to the right, y DOWN, origin = top-left corner. Replace for your video.
DEFAULT_ZONE = [(420, 300), (780, 300), (780, 620), (420, 620)]

PERSON_CLASS_ID = 0          # COCO class 0 = person
DEFAULT_WEIGHTS = "yolov8n.pt"

# Index of the layer whose activations Grad-CAM uses.
# In YOLOv8 the Detect head (index 22) consumes layers 15 (P3, stride 8),
# 18 (P4, stride 16) and 21 (P5, stride 32). A fixed layer only receives gradient from the
# heads it feeds, so the explained score is restricted to anchors from those scales
# (see YoloGradCAM.first_anchor): layer 15 -> P3/P4/P5, layer 18 -> P4/P5, layer 21 -> P5.
#
# EVIDENCE (evaluate_xai.py, deletion/insertion faithfulness, 4 factory clips, 32 frames total;
# mean of insertion-minus-deletion per clip, higher is better; random is about 0):
#                 clip1  clip3  clip4  clip5 | mean  worst clip
#     layer 21    0.11   0.67   0.72   0.53  | 0.51  0.11
#     layer 18    0.35   0.40   0.03   0.44  | 0.31  0.03
#     layer 15    0.33   0.41  -0.18   0.35  | 0.23 -0.18
#     auto        0.35   0.40   0.03   0.53  | 0.33  0.03
# Layer 21 has the best mean AND the best worst case, so it is the default. It is NOT universally
# best (near random on clip 1, where layer 18 wins), and all layers stay far below a box-location
# oracle (0.91-0.95). "auto" (layer feeding the head of the winning detection) did not help:
# the winning head does not follow person size. It is kept as an opt-in for reproducibility.
DEFAULT_CAM_LAYER = 21

BREACH_COLOR = (0, 0, 255)   # BGR red
SAFE_COLOR = (0, 200, 0)     # BGR green


# ============================================================================
# MODULE 3 - SUSTAINABILITY TELEMETRY
# ============================================================================
class TelemetryLogger(threading.Thread):
    """
    Samples hardware utilisation every `interval` seconds and appends one row to a CSV.

    Why a thread: the sampling period must be wall-clock (1 s) regardless of how
    slow the inference loop is. A thread (not asyncio) is the simplest correct tool.

    IMPORTANT: this logs UTILISATION, not energy. Energy (J) = power (W) x time (s).
    Afterwards you model power from utilisation (e.g. P = P_idle + (P_max - P_idle) * util)
    using the TDP of your CPU/GPU, then multiply by grid carbon intensity (gCO2/kWh).
    """

    FIELDS = [
        "timestamp", "elapsed_s",
        "cpu_percent_system",      # whole machine, 0-100
        "cpu_percent_process",     # this process; can exceed 100 on multi-core (100 = one full core)
        "ram_used_mb_system", "ram_percent_system",
        "ram_rss_mb_process",      # resident memory of this Python process
        "gpu_util_percent", "gpu_mem_used_mb", "gpu_mem_total_mb", "gpu_temp_c",
        "torch_cuda_alloc_mb",     # memory PyTorch itself allocated on GPU
        "frames_processed", "breach_frames", "xai_calls",
    ]

    def __init__(self, csv_path, stats, interval=1.0):
        super().__init__(daemon=True)
        self.csv_path = csv_path
        self.stats = stats                  # shared dict updated by the main loop
        self.interval = interval
        self._stop_evt = threading.Event()  # (not "_stop": Thread uses that name internally)
        self._proc = psutil.Process(os.getpid())
        self._t0 = None

    def stop(self):
        self._stop_evt.set()

    def _sample(self):
        vm = psutil.virtual_memory()
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - self._t0, 2),
            # interval=None => non-blocking, measures since the previous call (~1 s ago)
            "cpu_percent_system": psutil.cpu_percent(interval=None),
            "cpu_percent_process": self._proc.cpu_percent(interval=None),
            "ram_used_mb_system": round(vm.used / 1e6, 1),
            "ram_percent_system": vm.percent,
            "ram_rss_mb_process": round(self._proc.memory_info().rss / 1e6, 1),
            "gpu_util_percent": "", "gpu_mem_used_mb": "", "gpu_mem_total_mb": "",
            "gpu_temp_c": "", "torch_cuda_alloc_mb": "",
            "frames_processed": self.stats["frames"],
            "breach_frames": self.stats["breach_frames"],
            "xai_calls": self.stats["xai_calls"],
        }
        if GPUtil is not None:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    g = gpus[0]
                    row["gpu_util_percent"] = round(g.load * 100, 1)
                    row["gpu_mem_used_mb"] = round(g.memoryUsed, 1)
                    row["gpu_mem_total_mb"] = round(g.memoryTotal, 1)
                    row["gpu_temp_c"] = g.temperature
            except Exception:
                pass  # no NVIDIA driver / nvidia-smi: leave GPU columns empty
        if torch.cuda.is_available():
            row["torch_cuda_alloc_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
        return row

    def run(self):
        self._t0 = time.time()
        psutil.cpu_percent(interval=None)   # prime: the first call always returns 0.0
        self._proc.cpu_percent(interval=None)
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            # Event.wait returns True once stop() is called, so this loops once per interval
            while not self._stop_evt.wait(self.interval):
                writer.writerow(self._sample())
                f.flush()                    # survive crashes / Ctrl-C
            writer.writerow(self._sample())  # final sample on shutdown
            f.flush()


# ============================================================================
# MODULE 2 - XAII LAYER: Grad-CAM FOR YOLOv8
# ============================================================================
class YoloGradCAM:
    """
    Grad-CAM adapted to an object detector.

    A classifier has one score per class; YOLO has thousands of candidate boxes.
    The explained score is the highest 'person' confidence over the candidate anchors
    (restricted to anchors inside the breaching person's box when `target_box` is given):
        y_c = max_i  P(person | anchor i)
    then   alpha_k = mean_{x,y} d y_c / d A^k      (importance of feature map k)
           CAM     = ReLU( sum_k alpha_k * A^k )   (A = activations of the chosen layer)
    (Selvaraju et al., Grad-CAM, ICCV 2017.)

    LAYER CHOICE
      layer_idx = 15 / 18 / 21 : fixed layer (feeds the P3 / P4 / P5 detection head).
      layer_idx = "auto"       : head-matched. The winning anchor belongs to ONE detection scale
                                 (P3 small, P4 medium, P5 large person); the layer feeding that
                                 head is used. Its gradient is non-zero by construction, so the
                                 "wrong layer for this person size" failure cannot occur.
                                 `last_info` reports which scale/layer was used.

    Design note: this uses its OWN copy of the network. Ultralytics' predict() runs under
    torch.inference_mode and fuses Conv+BN in place; tensors created that way cannot be
    back-propagated through. A second 6 MB copy is the simplest robust fix.
    """

    SCALE_LAYERS = (15, 18, 21)       # layers feeding the P3, P4, P5 heads of YOLOv8
    SCALE_NAMES = ("P3", "P4", "P5")

    def __init__(self, weights, layer_idx, imgsz, device):
        self.imgsz = imgsz
        self.device = device
        self.auto = (layer_idx == "auto")
        self.layer_idx = None if self.auto else int(layer_idx)
        self.net = YOLO(weights).model.to(device).eval()   # DetectionModel (torch.nn.Module)
        # Detect output anchors are concatenated P3 | P4 | P5. A layer only receives gradient from
        # the heads it feeds, so a fixed layer may only explain anchors from those scales.
        self.n3, self.n4 = (imgsz // 8) ** 2, (imgsz // 16) ** 2
        self.first_anchor = 0 if self.auto else {
            15: 0, 18: self.n3, 21: self.n3 + self.n4}.get(self.layer_idx, 0)
        self._acts = {}                                     # layer index -> last activations
        hooked = set(self.SCALE_LAYERS) | (set() if self.auto else {self.layer_idx})
        for li in sorted(hooked):
            self.net.model[li].register_forward_hook(self._make_hook(li))
        self._warned_empty = False
        self.last_info = {}                                 # {"scale": "P4", "layer": 18}

    def _make_hook(self, layer_index):
        def hook(module, inputs, output):
            self._acts[layer_index] = output                # kept attached to the autograd graph
        return hook

    def _letterbox(self, frame_bgr):
        """Resize keeping aspect ratio, pad to square (same preprocessing idea as YOLO)."""
        h, w = frame_bgr.shape[:2]
        S = self.imgsz
        r = min(S / h, S / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (S - nh) // 2, (S - nw) // 2
        canvas = np.full((S, S, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame_bgr, (nw, nh))
        return canvas, (top, left, nh, nw)

    def __call__(self, frame_bgr, target_box=None):
        """
        Returns a float32 heatmap in [0,1] with the same HxW as the input frame.

        target_box: optional (x1, y1, x2, y2) in ORIGINAL-frame pixels. If given, the explained
        score is the best 'person' anchor whose centre lies inside that box, so the map explains
        THIS person (the one breaching the zone) instead of whichever person scores highest
        anywhere in the frame.
        """
        h, w = frame_bgr.shape[:2]
        canvas, (top, left, nh, nw) = self._letterbox(frame_bgr)
        rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
        x = (torch.from_numpy(rgb).float().div_(255.0).unsqueeze(0)
             .to(self.device).requires_grad_(True))  # input needs grad so the graph exists

        with torch.enable_grad():
            out = self.net(x)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (1, 4+nc, anchors)
            if not torch.is_tensor(pred) or pred.shape[1] <= 4 + PERSON_CLASS_ID:
                raise RuntimeError("Unexpected YOLO output format; Grad-CAM needs the raw "
                                   "(1, 4+nc, N) prediction tensor (YOLOv8 detect model).")
            person_scores = pred[0, 4 + PERSON_CLASS_ID]           # one score per anchor
            idx = torch.arange(person_scores.numel(), device=person_scores.device)
            valid = idx >= self.first_anchor                        # scales that reach the layer
            if target_box is not None:
                r = nh / h                                          # original -> letterboxed scale
                bx1, by1 = target_box[0] * r + left, target_box[1] * r + top
                bx2, by2 = target_box[2] * r + left, target_box[3] * r + top
                cx, cy = pred[0, 0].detach(), pred[0, 1].detach()   # anchor centres (input pixels)
                inside = (cx >= bx1) & (cx <= bx2) & (cy >= by1) & (cy <= by2) & valid
                if bool(inside.any()):
                    valid = inside
            masked = torch.where(valid, person_scores, torch.full_like(person_scores, -1.0))
            best = int(masked.argmax())                             # winning anchor index
            score = person_scores[best]

            scale = 0 if best < self.n3 else (1 if best < self.n3 + self.n4 else 2)
            layer = self.SCALE_LAYERS[scale] if self.auto else self.layer_idx
            self.last_info = {"scale": self.SCALE_NAMES[scale], "layer": layer}
            acts_t = self._acts[layer]
            grads = torch.autograd.grad(score, acts_t)[0]           # dscore / dA

        acts = acts_t.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)           # global-average-pooled grads
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1,1,h,w)
        cam = F.interpolate(cam, size=(self.imgsz, self.imgsz), mode="bilinear",
                            align_corners=False)[0, 0].cpu().numpy()
        cam = cam[top:top + nh, left:left + nw]                  # drop letterbox padding
        cam = cv2.resize(cam, (w, h))
        cmax = cam.max()
        if cmax > 1e-8:
            return (cam / cmax).astype(np.float32)
        if not self._warned_empty:  # an all-zero map is invisible, so say so once
            print("[xai] WARNING: Grad-CAM map is all zeros (either no gradient reaches the chosen "
                  "layer for the winning anchor, or the weighted sum is negative everywhere and "
                  "the ReLU removes it). Try --cam-layer auto.")
            self._warned_empty = True
        return np.zeros((h, w), np.float32)


def overlay_heatmap(frame, cam, strength=0.6):
    """
    Blend a JET heatmap into the frame; alpha follows CAM intensity so cold areas stay clear.

    out = frame * (1 - a) + heat * a, with a = strength * cam, computed with uint8 OpenCV
    operations (SIMD) instead of float32 NumPy arrays: same result within +-1 grey level, and
    much cheaper on a small CPU. The earlier float version cost about as much as the explanation
    itself (see the RUN SUMMARY 'Overlay cost' line).
    """
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = (cam * (strength * 255)).astype(np.uint8)
    a3 = cv2.merge([a, a, a])
    inv = cv2.bitwise_not(a3)                                   # 255 - a
    return cv2.add(cv2.multiply(frame, inv, scale=1.0 / 255.0),
                   cv2.multiply(heat, a3, scale=1.0 / 255.0))


# ============================================================================
# MODULE 1 - ZONE GEOMETRY + BREACH LOGIC
# ============================================================================
def parse_zone(zone_str):
    """'x1,y1;x2,y2;x3,y3;...'  ->  list of (x, y) ints"""
    pts = []
    for token in zone_str.split(";"):
        x, y = token.strip().split(",")
        pts.append((int(float(x)), int(float(y))))
    if len(pts) < 3:
        raise ValueError("A zone needs at least 3 points.")
    return pts


def build_zone_mask(zone_pts, frame_w, frame_h):
    """Binary mask (255 inside the polygon). Built ONCE, then each box test is a cheap crop+count."""
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(zone_pts, dtype=np.int32)], 255)
    return mask


def person_in_zone(box, zone_mask, zone_poly, mode, min_pixels):
    """
    mode 'bbox': any overlap between the person's box and the polygon (>= min_pixels pixels).
    mode 'foot': bottom-centre of the box (where the feet are) lies inside the polygon.
                 Far fewer false alarms when a person stands in FRONT of the zone in the image.
    """
    h, w = zone_mask.shape
    x1, y1, x2, y2 = [int(v) for v in box]
    if mode == "foot":
        foot = (float(np.clip((x1 + x2) / 2, 0, w - 1)), float(np.clip(y2, 0, h - 1)))
        return cv2.pointPolygonTest(zone_poly, foot, False) >= 0
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return False
    return cv2.countNonZero(zone_mask[y1:y2, x1:x2]) >= min_pixels


# ============================================================================
# ZONE HELPERS (how to get coordinates for YOUR video)
# ============================================================================
def pick_zone_interactive(frame):
    """Click polygon corners on the first frame. Enter = done, U = undo, R = reset, Esc = cancel."""
    pts, win = [], "Pick exclusion zone"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        for p in pts:
            cv2.circle(view, p, 4, (0, 255, 255), -1)
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts, np.int32)], len(pts) > 2, (0, 255, 255), 2)
        cv2.putText(view, "Click corners | Enter=done  U=undo  R=reset  Esc=cancel",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10) and len(pts) >= 3:
            break
        if k in (ord("u"), ord("U")) and pts:
            pts.pop()
        if k in (ord("r"), ord("R")):
            pts.clear()
        if k == 27:
            pts.clear()
            break
    cv2.destroyAllWindows()
    return pts


def save_zone_preview(frame, zone_pts, path="zone_preview.jpg", grid=100):
    """Headless alternative: frame + labelled pixel grid + current polygon. Read coordinates by eye."""
    view = frame.copy()
    h, w = view.shape[:2]
    for x in range(0, w, grid):
        cv2.line(view, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.putText(view, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for y in range(0, h, grid):
        cv2.line(view, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(view, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.polylines(view, [np.array(zone_pts, np.int32)], True, BREACH_COLOR, 2)
    cv2.imwrite(path, view)
    print(f"[zone] preview saved to {path}  (frame size {w}x{h})")


# ============================================================================
# DRAWING
# ============================================================================
def draw_zone(frame, zone_pts, breach):
    color = BREACH_COLOR if breach else SAFE_COLOR
    poly = np.array(zone_pts, np.int32)
    layer = frame.copy()
    cv2.fillPoly(layer, [poly], color)
    cv2.addWeighted(layer, 0.25, frame, 0.75, 0, dst=frame)
    cv2.polylines(frame, [poly], True, color, 2)


def draw_hud(frame, breach, fps, frame_idx, xai_active):
    text = "BREACH" if breach else "SAFE"
    color = BREACH_COLOR if breach else SAFE_COLOR
    cv2.rectangle(frame, (0, 0), (330, 62), (0, 0, 0), -1)
    cv2.putText(frame, f"STATE: {text}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS {fps:4.1f} | frame {frame_idx}" + (" | Grad-CAM" if xai_active else ""),
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def run(args):
    # ---- hardware / edge constraints ------------------------------------------------------
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.threads > 0:
        torch.set_num_threads(args.threads)   # cap CPU threads to mimic a small edge CPU
        cv2.setNumThreads(args.threads)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[video] {args.video}: {W}x{H} @ {src_fps:.1f} fps, {n_frames} frames")

    ok, first = cap.read()
    if not ok:
        sys.exit("Video has no readable frames.")

    zone_pts = parse_zone(args.zone) if args.zone else DEFAULT_ZONE
    if args.pick_zone:
        picked = pick_zone_interactive(first)
        if picked:
            print("\nUse this on the command line:\n  --zone \"" +
                  ";".join(f"{x},{y}" for x, y in picked) + "\"\n")
        return
    if args.preview_zone:
        save_zone_preview(first, zone_pts)
        return
    if any(x >= W or y >= H or x < 0 or y < 0 for x, y in zone_pts):
        print(f"[warn] some zone points fall outside the {W}x{H} frame - check your coordinates.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    zone_poly = np.array(zone_pts, np.int32)
    zone_mask = build_zone_mask(zone_pts, W, H)

    # ---- models ---------------------------------------------------------------------------
    det = YOLO(args.weights)                       # detector (used through predict())
    n_params = sum(p.numel() for p in det.model.parameters())
    size_mb = os.path.getsize(args.weights) / 1e6 if os.path.exists(args.weights) else float("nan")
    print(f"[model] {args.weights}: {n_params/1e6:.2f} M params, {size_mb:.1f} MB on disk, "
          f"device={device}, imgsz={args.imgsz}, stride={args.stride}, threads={args.threads or 'default'}")
    # --no-xai: skip the explanation module entirely (no second model copy, no Grad-CAM calls),
    # so energy/speed with and without explanations can be compared on the same video.
    cam_engine = None if args.no_xai else YoloGradCAM(args.weights, args.cam_layer, args.imgsz, device)

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H))

    # ---- telemetry thread -----------------------------------------------------------------
    stats = {"frames": 0, "breach_frames": 0, "xai_calls": 0}
    telemetry = TelemetryLogger(args.telemetry, stats, interval=1.0)
    telemetry.start()

    # ---- state ----------------------------------------------------------------------------
    last_boxes, last_breach = [], False     # reused on frames skipped by --stride
    last_cam = None
    det_time = xai_time = overlay_time = 0.0
    scale_counts = Counter()          # which detection scale/layer Grad-CAM used
    det_calls = 0
    fps_ema, idx = 0.0, 0
    t_start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and idx >= args.max_frames):
                break
            t_frame = time.time()

            # ---------------- MODULE 1: detection + zone test ----------------
            if idx % args.stride == 0:
                t0 = time.time()
                res = det.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                  classes=[PERSON_CLASS_ID], device=device, verbose=False)[0]
                det_time += time.time() - t0
                det_calls += 1
                boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
                confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
                last_boxes = [(b, c, person_in_zone(b, zone_mask, zone_poly, args.mode, args.min_pixels))
                              for b, c in zip(boxes, confs)]
                last_breach = any(inside for _, _, inside in last_boxes)

            breach = last_breach

            # ---------------- MODULE 2: Grad-CAM on breach only ----------------
            # (computed every --xai-every breach frames; cached in between to save energy)
            xai_active = False
            if breach:
                if cam_engine is not None and (last_cam is None or stats["breach_frames"] % args.xai_every == 0):
                    t0 = time.time()
                    try:
                        # explain the most confident person who is inside the zone
                        target = max((b for b in last_boxes if b[2]), key=lambda b: b[1])[0]
                        last_cam = cam_engine(frame, target)
                        scale_counts[f"{cam_engine.last_info['scale']}/layer{cam_engine.last_info['layer']}"] += 1
                        stats["xai_calls"] += 1
                    except Exception as e:  # never let XAI crash the safety loop
                        print(f"[xai] Grad-CAM failed: {e}")
                        last_cam = None
                    xai_time += time.time() - t0
                if cam_engine is not None and last_cam is not None:
                    t0 = time.time()
                    frame = overlay_heatmap(frame, last_cam)
                    overlay_time += time.time() - t0
                    xai_active = True
                stats["breach_frames"] += 1

            # ---------------- drawing ----------------
            draw_zone(frame, zone_pts, breach)
            for b, c, inside in last_boxes:
                x1, y1, x2, y2 = [int(v) for v in b]
                col = BREACH_COLOR if inside else SAFE_COLOR
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"person {c:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            dt = max(time.time() - t_frame, 1e-6)
            fps_ema = (1.0 / dt) if fps_ema == 0 else 0.9 * fps_ema + 0.1 * (1.0 / dt)
            draw_hud(frame, breach, fps_ema, idx, xai_active)

            writer.write(frame)
            if args.show:
                cv2.imshow("Safety Vision MVP (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            idx += 1
            stats["frames"] = idx
    finally:
        wall = time.time() - t_start
        telemetry.stop()
        telemetry.join(timeout=3)
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        print("\n================ RUN SUMMARY ================")
        print(f"frames processed      : {idx}  in {wall:.1f}s  ({idx / max(wall, 1e-6):.1f} fps end-to-end)")
        if det_calls:
            print(f"detector latency      : {1000 * det_time / det_calls:.1f} ms/inference ({det_calls} calls)")
        print(f"breach frames         : {stats['breach_frames']}")
        if scale_counts:
            print(f"Grad-CAM head/layer   : {dict(scale_counts)}")
        if stats["xai_calls"]:
            print(f"Grad-CAM cost         : {1000 * xai_time / stats['xai_calls']:.1f} ms/call "
                  f"({stats['xai_calls']} calls)")
        if stats["breach_frames"] and overlay_time:
            print(f"Overlay cost          : {1000 * overlay_time / stats['breach_frames']:.1f} ms/breach frame "
                  f"({overlay_time:.1f} s total)")
        print(f"output video          : {args.output}")
        print(f"telemetry             : {args.telemetry}")
        print("=============================================")


def parse_args():
    p = argparse.ArgumentParser(description="Safety Vision MVP: edge inference + Grad-CAM + telemetry")
    p.add_argument("--video", required=True, help="input MP4")
    p.add_argument("--output", default="output_safety.mp4")
    p.add_argument("--telemetry", default="telemetry_log.csv")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--zone", default=None, help='polygon "x1,y1;x2,y2;x3,y3;..." in original-frame pixels')
    p.add_argument("--mode", choices=["bbox", "foot"], default="bbox",
                   help="bbox: box/polygon overlap; foot: bottom-centre of box inside polygon")
    p.add_argument("--min-pixels", type=int, default=1,
                   help="bbox mode: minimum overlapping pixels to count as a breach")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640, help="inference size (multiple of 32); try 320 for edge")
    p.add_argument("--stride", type=int, default=1, help="run detector every N frames (edge frame-skipping)")
    p.add_argument("--threads", type=int, default=0, help="cap CPU threads (0 = library default)")
    p.add_argument("--device", default=None, help="'cpu', 'cuda:0', ... (default: auto)")
    p.add_argument("--cam-layer", type=lambda v: v if v == "auto" else int(v), default=DEFAULT_CAM_LAYER,
                   help='Grad-CAM layer: 15, 18, 21 or "auto" (layer feeding the head of the winning detection)')
    p.add_argument("--no-xai", action="store_true",
                   help="disable Grad-CAM entirely (for with/without-explanation energy comparisons)")
    p.add_argument("--xai-every", type=int, default=1, help="recompute Grad-CAM every N breach frames")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--show", action="store_true", help="live preview window")
    p.add_argument("--pick-zone", action="store_true", help="click polygon corners on frame 1, print --zone string")
    p.add_argument("--preview-zone", action="store_true", help="save zone_preview.jpg with a pixel grid and exit")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())