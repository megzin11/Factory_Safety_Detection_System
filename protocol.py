"""V2 evaluation rules shared by offline evaluation and video inference."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np


def match_anchor(pred, box, bounds=None, min_iou=0.5):
    """Match original xyxy detection to decoded YOLOv8 person proposals (5,N).

    Maximize IoU, breaking ties by confidence. Never substitute another scale.
    """
    x, y, w, h, conf = pred
    left, top, right, bottom = box
    x1, x2 = x-w/2, x+w/2
    y1, y2 = y-h/2, y+h/2
    # Post-NMS boxes are clipped to the unpadded image by the predictor.
    if bounds is not None:
        l, t, r, b = bounds
        x1, x2 = x1.clip(l,r), x2.clip(l,r)
        y1, y2 = y1.clip(t,b), y2.clip(t,b)
    dx = np.minimum(right, x2) - np.maximum(left, x1)
    dy = np.minimum(bottom, y2) - np.maximum(top, y1)
    inter = dx.clip(min=0) * dy.clip(min=0)
    union = (x2-x1)*(y2-y1) + (right-left)*(bottom-top) - inter
    iou = inter / np.maximum(union, 1e-9)
    valid = np.flatnonzero((iou >= min_iou) & np.isfinite(conf))
    if not len(valid):
        return None
    j = valid[np.lexsort((conf[valid], iou[valid]))[-1]]
    return int(j), float(iou[j]), float(conf[j])


def resolve_layer(anchor, size, requested):
    if size <= 0 or size % 32 or requested not in (15, 18, 21, "auto"):
        raise ValueError("Expected YOLOv8n layers 15/18/21/auto and a multiple of 32")
    for index, stride in enumerate((8, 16, 32)):
        anchor -= (size // stride)**2
        if anchor < 0:
            head = (15, 18, 21)[index]
            layer = head if requested == "auto" else requested
            return f"P{index+3}", layer, layer <= head
    raise ValueError("Unexpected YOLOv8n anchor index")


def explain_now(index, stride, every, breach_start):
    # Only draw on the source frame. Schedule relative to the current breach.
    return (breach_start is not None and index % stride == 0 and
            (index - breach_start) % every < stride)


def summarize(rows):
    result = []
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        valid = [r for r in group if r["status"] == "ok"]
        s = dict(method=method, n_frames=len(valid), attempted=len(group),
                 coverage=len(valid)/len(group),
                 empty_maps=sum(r["status"] == "empty_map" for r in group))
        for field in ("deletion_auc", "insertion_auc", "heat_in_box", "box_area_frac"):
            values = [r[field] for r in valid if r[field] != ""]
            s[field+"_mean"] = float(np.mean(values)) if values else ""
            if field.endswith("auc"):
                s[field+"_std"] = float(np.std(values, ddof=1)) if len(values)>1 else ""
        s["ins_minus_del"] = s["insertion_auc_mean"] - s["deletion_auc_mean"] if valid else ""
        s["enrichment"] = (s["heat_in_box_mean"]/s["box_area_frac_mean"]
                           if s["heat_in_box_mean"] != "" and s["box_area_frac_mean"] else "")
        result.append(s)
    return result


def digest(path):
    with Path(path).open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def write_metadata(path, args, device, **extra):
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "psutil"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           cwd=Path(__file__).parent, text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    hashes = {k: digest(v) for k,v in vars(args).items()
              if k in ("video", "weights") and Path(v).is_file()}
    data = dict(protocol="fixed-anchor-v2", utc=datetime.now(timezone.utc).isoformat(),
                revision=revision, python=platform.python_version(), packages=packages,
                arguments=vars(args), device=device, sha256=hashes, **extra)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
