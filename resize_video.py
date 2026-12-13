"""
Downscale a video with OpenCV only (no ffmpeg needed). Audio is dropped, which is fine here.

Usage:
    python resize_video.py INPUT.mp4 OUTPUT.mp4 [WIDTH]

WIDTH defaults to 1280 (720p-class). Height is computed to keep the aspect ratio.
"""
import sys

import cv2

src, dst = sys.argv[1], sys.argv[2]
new_w = int(sys.argv[3]) if len(sys.argv) > 3 else 1280

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Cannot open {src}")

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
h0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
new_h = int(h0 * new_w / w0) // 2 * 2  # keep height even
print(f"{int(w0)}x{int(h0)} -> {new_w}x{new_h} @ {fps:.1f} fps")

out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (new_w, new_h))
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA))
    n += 1
out.release()
cap.release()
print(f"Done: {n} frames written to {dst}")