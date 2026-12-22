#!/usr/bin/env python3
"""shelf_lines.py - detect horizontal shelf lines instead of objects.

Two independent detectors, drawn on the same output for comparison:
  P  projection profile of the vertical gradient (peaks = shelf edges)
  H  Hough segments on Canny edges, kept if near-horizontal and long

Example:
  python shelf_lines.py test_0.jpg --out shelf_0.jpg
"""
import argparse
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def projection_peaks(gray, min_gap, prom_frac):
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # robust profile: mean of the strongest 60% columns, so a local object cannot dominate
    prof = np.mean(np.sort(dy, axis=1)[:, int(0.4 * dy.shape[1]):], axis=1)
    prof = prof / (prof.max() + 1e-6)
    prof = gaussian_filter1d(prof, 2.0)
    peaks, props = find_peaks(prof, distance=min_gap, prominence=prom_frac * prof.max())
    return peaks, prof, props


def hough_peaks(gray, min_gap, min_len_frac):
    edges = cv2.Canny(gray, 50, 150)
    H, W = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                           minLineLength=int(min_len_frac * W), maxLineGap=int(0.05 * W))
    segs = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dx < 1 or dy > 0.03 * dx:      # near-horizontal only
                continue
            segs.append([int(x1), int(y1), int(x2), int(y2)])
    segs.sort(key=lambda s: -abs(s[2] - s[0]))
    ys = []
    for s in segs:
        y = (s[1] + s[3]) / 2
        if all(abs(y - q) > min_gap for q in ys):
            ys.append(y)
    return sorted(ys), segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1000, help="working width for detection")
    ap.add_argument("--min-gap", type=int, default=35, help="min distance between lines at working width")
    ap.add_argument("--prom", type=float, default=0.10)
    ap.add_argument("--min-len", type=float, default=0.25)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    H, W = img.shape[:2]
    scale = args.width / W
    small = cv2.resize(img, (args.width, int(H * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    inv = 1.0 / scale

    pks, prof, props = projection_peaks(gray, args.min_gap, args.prom)
    hys, segs = hough_peaks(gray, args.min_gap, args.min_len)
    print(f"image {W}x{H} -> work {args.width}x{h}")
    print(f"projection lines: {len(pks)} at y={[int(y * inv) for y in pks]}")
    print(f"hough lines     : {len(hys)} at y={[int(y * inv) for y in hys]}")

    out = img.copy()
    for y in pks:
        yy = int(y * inv)
        cv2.line(out, (0, yy), (W - 1, yy), (0, 255, 0), 3)
        cv2.putText(out, f"P{yy}", (4, max(18, yy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    for s in segs:
        s2 = [int(v * inv) for v in s]
        cv2.line(out, (s2[0], s2[1]), (s2[2], s2[3]), (0, 0, 255), 1)
    for y in hys:
        yy = int(y * inv)
        cv2.putText(out, f"H{yy}", (W - 90, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    # bands between projection lines (alternating tint)
    band_y = [0] + [int(y * inv) for y in pks] + [H]
    for i in range(len(band_y) - 1):
        if i % 2 == 0:
            ov = out.copy()
            cv2.rectangle(ov, (0, band_y[i]), (W - 1, band_y[i + 1]), (255, 200, 0), -1)
            out = cv2.addWeighted(ov, 0.18, out, 0.82, 0)
    cv2.imwrite(args.out, out)
    heights = [band_y[i + 1] - band_y[i] for i in range(len(band_y) - 1)]
    print("band heights:", heights)
    if args.json_out:
        json.dump({"image": args.image, "size": [W, H], "work_width": args.width,
                   "projection_y": [int(y * inv) for y in pks],
                   "hough_y": [int(y * inv) for y in hys],
                   "bands": [[band_y[i], band_y[i + 1]] for i in range(len(band_y) - 1)],
                   "hough_segments": segs}, open(args.json_out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
