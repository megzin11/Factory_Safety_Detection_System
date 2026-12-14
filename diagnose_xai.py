"""Replay selected V2 frames. All images stay local under runs/."""

import argparse
import csv
import json
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import evaluate_xai as ev
import main as pipe
from protocol import digest, match_anchor

CASES = [(4, 180), (4, 30), (2, 70), (2, 160), (3, 0), (5, 0)]
NAMES = [
    "gradcam_layer15",
    "gradcam_layer18",
    "gradcam_layer21",
    "gradcam_auto",
    "box_prior_oracle",
    "random",
]
LABELS = ["Layer 15", "Layer 18", "Layer 21", "Auto", "Box prior", "Random"]
COLORS = ["#2763bd", "#009575", "#ca6812", "#8c42ad", "#303b52", "#798794"]


def selected_scores(pred, anchor, box):
    """Measure both scores on exactly the same perturbed inputs."""
    x1, y1, x2, y2 = box
    x, y, scores = pred[:, 0], pred[:, 1], pred[:, 4]
    inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    values, indices = scores.masked_fill(~inside, -1).max(1)
    return torch.stack(
        (
            scores[:, anchor],
            values.clamp_min(0),
            ((values >= 0) & (indices != anchor)).float(),
            (values < 0).float(),
        ),
        1,
    )


@torch.no_grad()
def predict(net, images):
    x = np.ascontiguousarray(images[..., ::-1].transpose(0, 3, 1, 2))
    out = net(torch.from_numpy(x).float().div_(255))
    return out[0] if isinstance(out, (tuple, list)) else out


def random_orders(args, index):
    rng = np.random.default_rng(args["seed"])
    for _ in range(index + 1):
        orders = [
            rng.permutation(args["grid"] ** 2) for _ in range(args["random_seeds"])
        ]
    return orders


def measure(net, canvas, box, anchor, args, orders, baseline):
    size, g = args["imgsz"], args["grid"]
    axis = np.arange(size) * g // size
    ids = axis[:, None] * g + axis[None, :]
    steps = np.unique(np.round(np.linspace(0, g * g, args["steps"] + 1)).astype(int))
    blur = cv2.GaussianBlur(canvas, (0, 0), size / 25)
    curves = []
    for order in orders:
        ranks = np.argsort(order)[ids]
        batch = []
        for insertion in (False, True):
            for step in steps:
                mask = (ranks < step)[..., None]
                if insertion:
                    batch.append(np.where(mask, canvas, blur))
                else:
                    batch.append(
                        np.where(mask, 114 if baseline == "gray" else blur, canvas)
                    )
        n = args["batch"]
        values = np.concatenate(
            [
                selected_scores(
                    predict(net, np.stack(batch[i : i + n])), anchor, box
                ).numpy()
                for i in range(0, len(batch), n)
            ]
        ).reshape(2, len(steps), 4)
        # Normalize each scoring rule by its own intact confidence.
        if np.any(values[0, 0, :2] <= 0):
            raise ValueError("Cannot normalize a zero intact score")
        values[:, :, :2] /= values[0, 0, :2].copy()
        curves.append(values)
    return steps / (g * g), np.mean(curves, axis=0)


def render(path, frame, target, raw, anchor, scale, maps, rows, curves, title):
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), layout="constrained")
    fig.suptitle(
        title + f"     |     {scale}   ·   anchor {anchor}",
        fontsize=19,
        weight="bold",
        color="#172c45",
    )
    rgb = frame[..., ::-1]
    for j, ax in enumerate(axes.flat[:6]):
        ax.imshow(rgb)
        ax.set_axis_off()
        if j < 2:
            label = ["A   Selected person", "B   Matched proposal and centre"][j]
            x1, y1, x2, y2 = target if j == 0 else raw
            ax.add_patch(
                Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#00ffff", lw=2)
            )
            if j:
                ax.plot(
                    (x1 + x2) / 2, (y1 + y2) / 2, "+", color="#ffcc00", ms=16, mew=3
                )
        else:
            i = j - 2
            cam = maps[i]
            label = chr(65 + j) + "   " + LABELS[i]
            if cam is None:
                ax.clear()
                ax.text(
                    0.5,
                    0.5,
                    rows[i]["status"].replace("_", " ").upper(),
                    ha="center",
                    va="center",
                    color="#8c4255",
                    weight="bold",
                )
                ax.set_axis_off()
            else:
                ax.imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=0.85 * cam)
                label += f"    ·    {rows[i]['heat']:.1%} inside box"
        ax.set_title(label, loc="left", fontsize=12)
    for j, ax in enumerate(axes[2, :2]):
        for i, (x, y) in curves.items():
            ax.plot(
                x,
                y[j, :, 0],
                color=COLORS[i],
                label=LABELS[i],
                linestyle="--" if i == 3 else "-",
                lw=2,
            )
        ax.set_title(["G   Deletion", "H   Insertion"][j], loc="left")
        ax.set(xlabel="Fraction of cells", ylabel="Fixed score / intact score")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
    ax = axes[2, 2]
    ax.set_axis_off()
    ax.set_title("Insertion AUC − deletion AUC", loc="left")
    data = [
        [LABELS[i]]
        + [f"{r[k]:.3f}" if r[k] != "" else "—" for k in ("v2", "fixed", "dynamic")]
        for i, r in enumerate(rows)
    ]
    table = ax.table(
        cellText=data,
        colLabels=["Method", "Archive", "Fixed", "Dynamic"],
        cellLoc="center",
        bbox=[0, 0.15, 1, 0.81],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    ax.text(
        0, 0.02, "Local review only   /   Gray deletion, blurred insertion", fontsize=9
    )
    fig.savefig(path, dpi=135)
    plt.close(fig)


def replay(folder, video, idx, engines, out, sensitivity):
    meta = json.loads((folder / "evaluation.run.json").read_text())
    args = meta["arguments"]
    source = Path(f"factory{video}_720.mp4")
    if (
        meta["protocol"] != "fixed-anchor-v2"
        or digest(source) != meta["sha256"]["video"]
    ):
        raise ValueError(f"Unexpected protocol or source for {source}")
    if digest("yolov8n.pt") != meta["sha256"]["weights"]:
        raise ValueError("Weights differ from V2")
    with (folder / "xai_eval_per_frame.csv").open(newline="") as f:
        stored = {r["method"]: r for r in csv.DictReader(f) if int(r["frame"]) == idx}
    ref = stored["gradcam_auto"]
    anchor = int(ref["anchor"])
    target = np.array(ref["target_xyxy"].split(), dtype=np.float32)
    cap = cv2.VideoCapture(str(source))
    try:
        for _ in range(idx + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {source} up to frame {idx}")
    finally:
        cap.release()
    size, g = args["imgsz"], args["grid"]
    if size != 416 or args["device"] != "cpu":
        raise ValueError("This replay expects the 416 px CPU experiment")
    params = ev.letterbox_params(*frame.shape[:2], size)
    r, top, left, nh, nw = params
    canvas = ev.to_canvas(frame, size, params, 114)
    box = tuple(v * r + pad for v, pad in zip(target, (left, top, left, top)))
    net = engines[0].net
    pred = predict(net, canvas[None])[0, :5].numpy()
    match = match_anchor(pred, box, (left, top, left + nw, top + nh))
    if (
        match is None
        or match[0] != anchor
        or abs(match[2] - float(ref["intact_score"])) > 1e-4
    ):
        raise ValueError(f"Cannot reproduce anchor {anchor} at {source} frame {idx}")
    x, y, w, h = pred[:4, anchor]
    raw = (
        np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]) - [left, top, left, top]
    ) / r
    axis = np.arange(size) * g // size
    ids = axis[:, None] * g + axis[None, :]
    counts = np.bincount(ids.ravel())
    maps = [engine(frame, target, match=match) for engine in engines]
    rows, points, plots = [], [], {}
    for baseline in ["gray", "blur"] if sensitivity else ["gray"]:
        for i, name in enumerate(NAMES):
            old = stored[name]
            status = engines[i].last_info["status"] if i < 4 else "ok"
            oldscore = (
                float(old["insertion_auc"]) - float(old["deletion_auc"])
                if old["status"] == "ok"
                else ""
            )
            row = {
                "video": video,
                "frame": idx,
                "anchor": anchor,
                "scale": ref["winning_scale"],
                "method": name,
                "baseline": baseline,
                "status": status,
                "archive_status": old["status"],
                "v2": oldscore,
                "heat": "",
                "fixed": "",
                "dynamic": "",
                "switch_rate": "",
                "no_candidate_rate": "",
                "check": "status_changed" if old["status"] != status else "unavailable",
            }
            rows.append(row)
            if status != "ok":
                continue
            if i == 5:
                orders = random_orders(args, meta["selected_frames"].index(idx))
            else:
                if i < 4:
                    cam = maps[i]
                    x1, y1, x2, y2 = np.rint(target).astype(int)
                    row["heat"] = float(cam[y1:y2, x1:x2].sum()) / float(cam.sum())
                    heat = ev.to_canvas(cam, size, params, 0.0)
                else:
                    heat = ev.box_prior_map(box, size)
                orders = [ev.order_from_map(heat, ids, counts, g * g)]
            fractions, values = measure(
                net, canvas, box, anchor, args, orders, baseline
            )
            if baseline == "gray":
                plots[i] = (fractions, values)
            for col, key in enumerate(("fixed", "dynamic")):
                row[key] = ev.auc(fractions, values[1, :, col]) - ev.auc(
                    fractions, values[0, :, col]
                )
            row["switch_rate"], row["no_candidate_rate"] = values[:, 1:-1, 2:].mean(
                axis=(0, 1)
            )
            if oldscore != "":
                row["check"] = (
                    "sensitivity"
                    if baseline != "gray"
                    else "match"
                    if abs(row["fixed"] - oldscore) < 1e-4
                    else "score_changed"
                )
            for j, kind in enumerate(("deletion", "insertion")):
                for frac, vals in zip(fractions, values[j]):
                    points.append([video, idx, name, baseline, kind, frac, *vals])
    render(
        out / f"video{video}_frame{idx}.png",
        frame,
        target,
        raw,
        anchor,
        ref["winning_scale"],
        maps,
        rows[:6],
        plots,
        f"Factory {video}   /   Frame {idx}",
    )
    return rows, points


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("runs/v2_full_20261213_163353")
    )
    parser.add_argument(
        "--all", action="store_true", help="Replay all six selected cases"
    )
    parser.add_argument(
        "--sensitivity", action="store_true", help="Also compare blurred deletion"
    )
    args = parser.parse_args()
    out = Path("runs") / datetime.now().strftime("diagnostics_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    if not Path("yolov8n.pt").is_file():
        parser.error("Run from the project root containing the local YOLOv8n weights")
    engines = [
        pipe.YoloGradCAM("yolov8n.pt", layer, 416, "cpu")
        for layer in (15, 18, 21, "auto")
    ]
    rows, points = [], []
    for video, idx in CASES if args.all else CASES[:1]:
        print(f"Replaying video {video}, frame {idx}", flush=True)
        results, curves = replay(
            args.source / f"video{video}", video, idx, engines, out, args.sensitivity
        )
        rows.extend(results)
        points.extend(curves)
        for r in results[:6]:
            print(r["method"], r["check"], r["status"], r["fixed"], r["dynamic"])
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "video",
                "frame",
                "method",
                "baseline",
                "kind",
                "fraction",
                "fixed",
                "dynamic",
                "switched",
                "no_candidate",
            ]
        )
        writer.writerows(points)
    with zipfile.ZipFile(out / "metrics.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("scores.csv", "curves.csv"):
            z.write(out / name, name)
    print("Local figures:", out, " | Numeric results:", out / "metrics.zip")
    if any(r["check"].endswith("changed") for r in rows):
        print(
            "WARNING: V2 reproduction differs. Inspect scores.csv before interpreting."
        )


if __name__ == "__main__":
    run()
