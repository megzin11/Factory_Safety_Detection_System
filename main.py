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
from protocol import match_anchor, resolve_layer, explain_now, write_metadata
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

# Match the target head by default to avoid disconnected feature layers.
DEFAULT_CAM_LAYER = "auto"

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
            "elapsed_s": round(time.perf_counter() - self._t0, 6),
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
        self._t0 = time.perf_counter()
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

    Match one YOLOv8n proposal by IoU on the intact frame. Keep its raw index
    fixed across layers. Return None plus last_info for unavailable maps.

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
        resolve_layer(0, imgsz, layer_idx)
        self._acts = {}                                     # layer index -> last activations
        hooked = set(self.SCALE_LAYERS) | (set() if self.auto else {self.layer_idx})
        for li in sorted(hooked):
            self.net.model[li].register_forward_hook(self._make_hook(li))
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

    def __call__(self, frame_bgr, target_box, match=None):
        self.last_info = {"status": "no_match"}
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
            if pred.shape[-1] != sum((self.imgsz // d)**2 for d in (8,16,32)):
                raise RuntimeError("Unexpected YOLOv8n candidate layout")
            if match is None:
                r = self.imgsz / max(h,w)
                box = np.asarray(target_box)*r + [left,top,left,top]
                match = match_anchor(pred[0,:5].detach().cpu().numpy(), box,
                                     (left, top, left+nw, top+nh))
            if match is None:
                return None
            best, overlap, confidence = match
            scale, layer, connected = resolve_layer(best, self.imgsz,
                                                   "auto" if self.auto else self.layer_idx)
            self.last_info = dict(scale=scale, layer=layer, anchor=best, iou=overlap,
                                  status="disconnected")
            if confidence < 0.05:
                self.last_info["status"] = "low_score"
                return None
            if not connected:
                return None
            score = pred[0, 4 + PERSON_CLASS_ID, best]
            acts_t = self._acts[layer]
            grads = torch.autograd.grad(score, acts_t)[0]

        acts = acts_t.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)           # global-average-pooled grads
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1,1,h,w)
        cam = F.interpolate(cam, size=(self.imgsz, self.imgsz), mode="bilinear",
                            align_corners=False)[0, 0].cpu().numpy()
        cam = cam[top:top + nh, left:left + nw]                  # drop letterbox padding
        cam = cv2.resize(cam, (w, h))
        cmax = cam.max()
        if not np.isfinite(cmax) or cmax <= 1e-8:
            self.last_info["status"] = "empty_map"
            return None
        self.last_info["status"] = "ok"
        return (cam / cmax).astype(np.float32)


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
    if min(args.stride, args.xai_every) < 1:
        raise ValueError("stride and xai-every must be positive")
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
    breach_start = None
    outcomes = Counter()
    det_time = xai_time = overlay_time = 0.0
    scale_counts = Counter()          # which detection scale/layer Grad-CAM used
    det_calls = 0
    fps_ema, idx = 0.0, 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and idx >= args.max_frames):
                break
            t_frame = time.perf_counter()

            # ---------------- MODULE 1: detection + zone test ----------------
            if idx % args.stride == 0:
                t0 = time.perf_counter()
                res = det.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                  rect=False, classes=[PERSON_CLASS_ID], device=device, verbose=False)[0]
                det_time += time.perf_counter() - t0
                det_calls += 1
                boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
                confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
                last_boxes = [(b, c, person_in_zone(b, zone_mask, zone_poly, args.mode, args.min_pixels))
                              for b, c in zip(boxes, confs)]
                last_breach = any(inside for _, _, inside in last_boxes)

            breach = last_breach

            # ---------------- MODULE 2: Grad-CAM on breach only ----------------
            xai_active = False
            if not breach:
                breach_start = None
            else:
                stats["breach_frames"] += 1
                if breach_start is None:
                    breach_start = idx
                if cam_engine is not None and explain_now(idx, args.stride, args.xai_every, breach_start):
                    target = max((b for b in last_boxes if b[2]), key=lambda b: b[1])[0]
                    t0 = time.perf_counter()
                    stats["xai_calls"] += 1
                    try:
                        cam = cam_engine(frame, target)
                        info = cam_engine.last_info
                        outcomes[info["status"]] += 1
                        if cam is not None:
                            scale_counts[f"{info['scale']}/layer{info['layer']}"] += 1
                    except Exception as exc:
                        print(f"[xai] Grad-CAM failed: {exc}")
                        outcomes["error"] += 1
                        cam = None
                    xai_time += time.perf_counter() - t0
                    if cam is not None:
                        t0 = time.perf_counter()
                        frame = overlay_heatmap(frame, cam)
                        overlay_time += time.perf_counter() - t0
                        xai_active = True

            # ---------------- drawing ----------------
            draw_zone(frame, zone_pts, breach)
            for b, c, inside in last_boxes:
                x1, y1, x2, y2 = [int(v) for v in b]
                col = BREACH_COLOR if inside else SAFE_COLOR
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"person {c:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            dt = max(time.perf_counter() - t_frame, 1e-6)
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
        wall = time.perf_counter() - t_start
        telemetry.stop()
        telemetry.join(timeout=3)
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

        print("\n================ RUN SUMMARY ================")
        print(f"frames processed      : {idx}  in {wall:.1f}s  ({idx / max(wall, 1e-6):.1f} fps end-to-end)")
        if det_calls:
            print(f"detector latency      : {1000 * det_time / det_calls:.1f} ms/inference ({det_calls} calls)")
        print(f"breach frames         : {stats['breach_frames']}")
        write_metadata(args.telemetry + ".run.json", args, device, stats=stats,
                       zone=zone_pts, outcomes=dict(outcomes), seconds=wall,
                       detection_s=det_time, attribution_s=xai_time, overlay_s=overlay_time)
        if scale_counts:
            print(f"Grad-CAM head/layer   : {dict(scale_counts)}")
        if stats["xai_calls"]:
            print(f"Grad-CAM cost         : {1000 * xai_time / stats['xai_calls']:.1f} ms/call "
                  f"({stats['xai_calls']} calls)")
        if stats["breach_frames"] and overlay_time:
            print(f"Overlay cost          : {1000 * overlay_time / outcomes['ok']:.1f} ms/rendered map "
                  f"({overlay_time:.1f} s total)")
        print(f"output video          : {args.output}")
        print(f"telemetry             : {args.telemetry}")
        print("=============================================")


def parse_args():
    p = argparse.ArgumentParser(description="Safety Vision MVP: edge inference + Grad-CAM + telemetry")
    p.add_argument("--video", required=True, help="input MP4")
    p.add_argument("--output", default="output_v2.mp4")
    p.add_argument("--telemetry", default="telemetry_v2.csv")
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