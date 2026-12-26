r"""RGB-derived leaf digital scanner (not actual X-ray or thermal imaging).
Install: pip install opencv-python numpy
Run: python leaf_digital_scanner.py
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

INPUT = r"D:\Plant desices new paper"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
RED = (25, 35, 255)
CYAN = (255, 220, 55)
GREEN = (95, 235, 100)
WHITE = (240, 244, 248)


def load(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def save(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Cannot save {path}")
    data.tofile(str(path))


def preprocess(image):
    h, w = image.shape[:2]
    scale = min(1, 1200 / max(h, w))
    return cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()


def scan(image, sensitivity=1.0):
    image = preprocess(image)
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    green = cv2.inRange(hsv, (35, 28, 30), (95, 255, 255))
    radius = max(4, round(min(h,w)*0.035))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    near_leaf = cv2.dilate(green, kernel)
    brown = cv2.inRange(hsv, (0, 45, 25), (24, 255, 225))
    yellow = cv2.inRange(hsv, (25, 55, 45), (34, 255, 255))
    mask = cv2.bitwise_and(cv2.bitwise_or(brown, yellow), near_leaf)
    k = max(3, round(min(h,w)*.005) | 1)
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    accepted = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) < max(12, h*w*.00025/sensitivity):
            continue
        cv2.drawContours(accepted, [contour], -1, 255, cv2.FILLED)
        x,y,bw,bh = cv2.boundingRect(contour)
        pad = max(3, round(min(h,w)*.008))
        boxes.append((max(0,x-pad),max(0,y-pad),min(w-1,x+bw+pad),min(h-1,y+bh+pad)))
    # Merge overlapping regions.
    merged = []
    for r in boxes:
        i = 0
        while i < len(merged):
            a = merged[i]
            if r[0] <= a[2] and r[2] >= a[0] and r[1] <= a[3] and r[3] >= a[1]:
                r = (min(r[0],a[0]), min(r[1],a[1]), max(r[2],a[2]), max(r[3],a[3]))
                merged.pop(i)
                i = 0
            else:
                i += 1
        merged.append(r)

    # X-ray-inspired, contrast-enhanced visible-light grayscale imaging.
    # No internal tissue or real radiographic information is inferred.
    luminance = lab[:,:,0]
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(luminance)
    xray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Blue/cyan false-colour scan of the contrast-enhanced image.
    xray = np.clip(xray.astype(np.float32) * np.array([1.0,.91,.62]),0,255).astype(np.uint8)
    edges = cv2.Canny(gray, 65, 140)
    xray[edges > 0] = np.clip(xray[edges > 0].astype(np.int16)+25,0,255).astype(np.uint8)

    # Heat overlay is smoothed candidate-mask strength, NOT temperature,
    # disease probability or calibrated severity.
    sigma = max(1.0, min(h,w)*.006)
    response = cv2.GaussianBlur(accepted, (0,0), sigma)
    heat = cv2.applyColorMap(response, cv2.COLORMAP_TURBO)
    base = (image.astype(np.float32)*.40).astype(np.uint8)
    alpha = (response.astype(np.float32)/255 * .85)[:,:,None]
    overlay = (base*(1-alpha) + heat*alpha).astype(np.uint8)

    thickness = max(2, round(min(h,w)/240))
    original = image.copy()
    for i,(x1,y1,x2,y2) in enumerate(merged,1):
        for view in (original, xray, overlay):
            cv2.rectangle(view,(x1,y1),(x2,y2),RED,thickness,cv2.LINE_AA)
            cv2.putText(view,f"ROI {i}",(x1,max(13,y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,RED,1,cv2.LINE_AA)
    status = ("SUSPECTED LESIONS" if merged else
              "UNCERTAIN - LOW GREEN AREA" if np.count_nonzero(green)<.015*h*w
              else "NO LESION DETECTED")
    return original, xray, overlay, response, status, len(merged)


def tile(image, title, status, count, width=660, height=490):
    panel = np.full((height,width,3),(17,21,26),np.uint8)
    color = RED if count else (0,185,235) if status.startswith("UNCERTAIN") else GREEN
    h,w = image.shape[:2]
    s = min((width-20)/w,(height-85)/h)
    nw,nh=max(1,round(w*s)),max(1,round(h*s))
    im=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    x,y=(width-nw)//2,42+(height-85-nh)//2
    panel[y:y+nh,x:x+nw]=im
    cv2.rectangle(panel,(1,1),(width-2,height-2),(80,105,120),1)
    cv2.putText(panel,title[:42],(12,28),cv2.FONT_HERSHEY_SIMPLEX,.63,CYAN,1,cv2.LINE_AA)
    cv2.putText(panel,status,(12,height-15),cv2.FONT_HERSHEY_SIMPLEX,.57,color,2,cv2.LINE_AA)
    cv2.putText(panel,f"ROI: {count}",(width-110,height-15),cv2.FONT_HERSHEY_SIMPLEX,.55,WHITE,1,cv2.LINE_AA)
    return panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default=INPUT)
    p.add_argument("--sensitivity",type=float,default=1.0)
    args=p.parse_args()
    if args.sensitivity<=0:
        p.error("Sensitivity must be positive")
    root=Path(args.input)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")
    output=root/"Digital_Scanner_Results"
    output.mkdir(exist_ok=True)
    paths=sorted(f for f in root.iterdir() if f.is_file() and f.suffix.lower() in EXT)
    rows=[]
    for i,f in enumerate(paths,1):
        image=load(f)
        if image is None:
            print(f"Skipped unreadable image: {f.name}")
            continue
        original,xray,heat,response,status,count=scan(image,args.sensitivity)
        prefix=f"{i:03d}_{f.stem}"
        save(output/f"{prefix}_rgb.png",original)
        save(output/f"{prefix}_digital_scan.png",xray)
        save(output/f"{prefix}_lesion_heatmap.png",heat)
        save(output/f"{prefix}_candidate_response.png",response)
        row=np.hstack([tile(original,f"{i:02d} | RGB DETECTION",status,count),
                       tile(xray,"X-RAY-STYLE RGB SCAN",status,count),
                       tile(heat,"CANDIDATE LESION HEATMAP",status,count)])
        save(output/f"{prefix}_scanner_panel.png",row)
        rows.append(row)
        print(f"{f.name}: {status} | {count} candidate regions")
    if not rows:
        raise SystemExit("No readable images found.")
    width=rows[0].shape[1]
    header=np.full((100,width,3),(12,17,23),np.uint8)
    cv2.putText(header,"DIGITAL LEAF LESION SCANNER",(22,43),
                cv2.FONT_HERSHEY_SIMPLEX,1.1,CYAN,2,cv2.LINE_AA)
    cv2.putText(header,"RGB-derived visualization | red boxes = candidate lesions | not actual X-ray or temperature",
                (22,78),cv2.FONT_HERSHEY_SIMPLEX,.68,WHITE,1,cv2.LINE_AA)
    gap=np.full((12,width,3),(12,17,23),np.uint8)
    combined=[header]
    for row in rows:
        combined.extend([row,gap])
    save(output/"Digital_Leaf_Scanner_Collage.png",np.vstack(combined))
    print(f"Results saved in: {output}")


if __name__=="__main__":
    main()
