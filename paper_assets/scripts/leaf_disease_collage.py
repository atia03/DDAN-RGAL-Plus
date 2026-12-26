r"""Candidate leaf lesion detection and CCTV-style collage.
Install: pip install opencv-python numpy
Run: python leaf_disease_collage.py
Optional: python leaf_disease_collage.py --input "D:\another folder"
"""
import argparse
from pathlib import Path
import math
import cv2
import numpy as np

DEFAULT_FOLDER = r"D:\Plant desices new paper"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
RED = (25, 35, 245)
GREEN = (75, 210, 100)
WHITE = (245, 245, 245)


def read_image(path):
    # Works with Unicode Windows paths.
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path, image):
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data.tofile(str(path))


def resize_limit(img, limit=1600):
    h, w = img.shape[:2]
    if max(h, w) <= limit:
        return img.copy()
    scale = limit / max(h, w)
    return cv2.resize(img, (round(w * scale), round(h * scale)),
                      interpolation=cv2.INTER_AREA)


def annotate(image, sensitivity=1.0):
    im = resize_limit(image)
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)

    # Green tissue provides a spatial anchor to reject much of the background.
    green = cv2.inRange(hsv, (35, 28, 30), (95, 255, 255))
    radius = max(5, round(min(h, w) * 0.035))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * radius + 1, 2 * radius + 1))
    vicinity = cv2.dilate(green, kernel)
    # Brown/orange and yellow patches near green tissue.
    brown = cv2.inRange(hsv, (0, 48, 28), (24, 255, 220))
    yellow = cv2.inRange(hsv, (25, 55, 50), (34, 255, 255))
    candidates = cv2.bitwise_and(cv2.bitwise_or(brown, yellow), vicinity)
    k = max(3, round(min(h, w) * 0.005) | 1)
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, small)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, small)

    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(12, h * w * 0.00025 / sensitivity)
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            x, y, bw, bh = cv2.boundingRect(contour)
            boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    # Merge overlapping padded rectangles to reduce visual clutter.
    merged = []
    pad = max(3, round(min(h, w) * 0.008))
    for x, y, bw, bh in boxes:
        rect = (max(0, x-pad), max(0, y-pad),
                min(w-1, x+bw+pad), min(h-1, y+bh+pad))
        i = 0
        while i < len(merged):
            a = merged[i]
            if rect[0] <= a[2] and rect[2] >= a[0] and rect[1] <= a[3] and rect[3] >= a[1]:
                rect = (min(rect[0], a[0]), min(rect[1], a[1]),
                        max(rect[2], a[2]), max(rect[3], a[3]))
                merged.pop(i)
                i = 0
            else:
                i += 1
        merged.append(rect)

    out = im.copy()
    thickness = max(2, round(min(h, w) / 250))
    for x1, y1, x2, y2 in merged:
        cv2.rectangle(out, (x1, y1), (x2, y2), RED, thickness, cv2.LINE_AA)

    if merged:
        status = "SUSPECTED LESIONS"
    elif np.count_nonzero(green) < 0.015 * h * w:
        status = "UNCERTAIN - LOW GREEN AREA"
    else:
        status = "NO LESION DETECTED"
    return out, status, len(merged)


def panel(image, name, status, count, width=800, height=650):
    p = np.full((height, width, 3), (22, 24, 28), np.uint8)
    color = RED if count else (0, 185, 230) if status.startswith("UNCERTAIN") else GREEN
    scale = min((width-24) / image.shape[1], (height-100) / image.shape[0])
    photo = cv2.resize(image, (max(1, round(image.shape[1]*scale)),
                              max(1, round(image.shape[0]*scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ph, pw = photo.shape[:2]
    x, y = (width-pw)//2, 50+(height-100-ph)//2
    p[y:y+ph, x:x+pw] = photo
    cv2.rectangle(p, (1, 1), (width-2, height-2), color, 2)
    cv2.circle(p, (22, 24), 6, color, -1, cv2.LINE_AA)
    cv2.putText(p, f"CAM | {name[:32]}", (38, 32), cv2.FONT_HERSHEY_SIMPLEX,
                .76, WHITE, 2, cv2.LINE_AA)
    cv2.putText(p, status, (16, height-20), cv2.FONT_HERSHEY_SIMPLEX,
                .69, color, 2, cv2.LINE_AA)
    cv2.putText(p, f"ROI: {count}", (width-135, height-20),
                cv2.FONT_HERSHEY_SIMPLEX, .65, WHITE, 2, cv2.LINE_AA)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_FOLDER)
    parser.add_argument("--sensitivity", type=float, default=1.0,
                        help="Higher values retain smaller candidate regions.")
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    if args.sensitivity <= 0 or args.columns <= 0:
        parser.error("Sensitivity and columns must be positive.")
    root = Path(args.input)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")
    paths = sorted(p for p in root.iterdir() if p.is_file()
                   and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise SystemExit(f"No supported images found in {root}")
    output = root / "Disease_Detection_Results"
    output.mkdir(exist_ok=True)
    tiles = []
    for i, path in enumerate(paths, 1):
        image = read_image(path)
        if image is None:
            print(f"Skipped unreadable image: {path.name}")
            continue
        annotated, status, n = annotate(image, args.sensitivity)
        tile = panel(annotated, f"{i:02d} - {path.stem}", status, n)
        save_image(output / f"{i:03d}_{path.stem}_detected.png", tile)
        tiles.append(tile)
        print(f"{path.name}: {status} | {n} regions")
    if not tiles:
        raise SystemExit("No images could be decoded.")
    cols = min(args.columns, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    h, w = tiles[0].shape[:2]
    gap, header = 14, 84
    collage = np.full((header + rows*h + (rows+1)*gap,
                       cols*w + (cols+1)*gap, 3), (12, 14, 18), np.uint8)
    cv2.putText(collage, "LEAF LESION SCREENING | CCTV VIEW",
                (gap+8, 47), cv2.FONT_HERSHEY_SIMPLEX,
                min(1.1, collage.shape[1]/850), WHITE, 2, cv2.LINE_AA)
    cv2.putText(collage, "Color-based candidate regions - not a validated diagnosis",
                (gap+8, 72), cv2.FONT_HERSHEY_SIMPLEX, .6, (160, 170, 180), 1, cv2.LINE_AA)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = header + gap + r*(h+gap), gap + c*(w+gap)
        collage[y:y+h, x:x+w] = tile
    target = output / "Leaf_Disease_Collage.png"
    save_image(target, collage)
    print(f"\nCollage saved: {target}")


if __name__ == "__main__":
    main()

