"""Generate a journal figure from Leaf_Images_100.zip. Python 3.10+.
Install: python -m pip install numpy matplotlib opencv-python-headless pillow
Run: python leaf_figure.py
Or: python leaf_figure.py images.zip --out figures --names 07.jpg 15.jpg 04.jpg
"""
import argparse
import csv
import random
import zipfile
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

ROOT = Path(r"D:\Plant desices new paper")
DEFAULT = ROOT / "Leaf_Images_100.zip"
INK, TEAL, GREY = "#142D40", "#006F70", "#435868"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                     "pdf.fonttype":42, "ps.fonttype":42, "text.color":INK})

def process_leaf_authentic(img):
    """Original 600 px HSV thresholds, morphology and contour-area cutoff."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    def kernel(n):
        return np.ones((n,n), np.uint8)
    green = cv2.inRange(hsv,(25,40,40),(95,255,255))
    green = cv2.morphologyEx(green,cv2.MORPH_CLOSE,kernel(11))
    brown = cv2.inRange(hsv,(0,50,20),(25,255,200))
    yellow = cv2.inRange(hsv,(20,50,50),(35,255,255))
    mask = cv2.bitwise_and(brown | yellow,cv2.dilate(green,kernel(15)))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel(5))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel(15))
    heat = cv2.GaussianBlur(mask,(61,61),0).astype(float)/255
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c)>80]
    raw = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    overlay = raw.copy()
    for color,width in [((23,28,36),7),((255,255,255),3)]:
        cv2.drawContours(overlay,valid,-1,color,width,cv2.LINE_AA)
    g,m = cv2.countNonZero(green),cv2.countNonZero(mask)
    # The masks may overlap. This ratio is unbounded and is not disease severity.
    metrics = dict(green_px=g, candidate_px=m, contours_gt80=len(valid),
                   candidate_to_green_pct=100*m/g if g else None,
                   candidate_frame_pct=100*m/mask.size)
    return raw,heat,overlay,metrics

def samples(path,seed,names):
    with zipfile.ZipFile(path) as z:
        files = sorted([i for i in z.infolist() if not i.is_dir()
                        and Path(i.filename).suffix.lower() in {'.jpeg','.jpg','.png'}
                        and '__MACOSX' not in i.filename],key=lambda i:i.filename)
        if names:
            chosen=[]
            for name in names:
                hits=[i for i in files if name in (i.filename,Path(i.filename).name)]
                if len(hits)!=1:
                    raise ValueError(f"Missing or ambiguous image: {name}")
                chosen.append(hits[0])
        else:
            chosen=random.Random(seed).sample(files,len(files))
        rows=[]
        for info in chosen:
            try:
                data=np.frombuffer(z.read(info),np.uint8)
                im=cv2.imdecode(data,cv2.IMREAD_COLOR) if data.size else None
            except cv2.error:
                im=None
            if im is None:
                if names:
                    raise ValueError(f"Unreadable image: {info.filename}")
                continue
            rows.append((info.filename,*process_leaf_authentic(cv2.resize(im,(600,600)))))
            if len(rows)==3:
                break
        if not rows:
            raise ValueError("No readable JPEG or PNG images found.")
        return rows

def generate(zip_path=DEFAULT,out=None,seed=42,names=None,preview=False):
    zip_path=Path(zip_path)
    out=Path(out) if out else zip_path.parent
    rows=samples(zip_path,seed,names)
    out.mkdir(parents=True,exist_ok=True)
    stem=out/("Leaf_preview" if preview else "Figure6_Final_Scanner")
    n=len(rows)
    h=1.76*n+1.42
    fig=plt.figure(figsize=(7.35,h),facecolor="white")
    def box(x,y,w,b):
        return fig.add_axes([x/7.35,1-(y+b)/h,w/7.35,b/h])
    def label(x,y,s,size=8,**kw):
        fig.text(x/7.35,1-y/h,s,fontsize=size,va="center",**kw)
    label(.08,.16,"Leaf colour segmentation",13,weight="bold")
    label(7.26,.16,"PREVIEW  /  REPROCESSED RGB PANELS" if preview else "HSV  /  QUALITATIVE ANALYSIS",
          7,color=TEAL,ha="right",weight="bold")
    xs=[.08,1.83,3.58,5.41]
    for x,key,title in zip(xs,"abcd",["RGB image","Smoothed mask","Region outlines","Mask statistics"]):
        label(x,.47,f"({key})",8.2,weight="bold",color=TEAL)
        label(x+.25,.47,title,8.2,weight="bold")
    records=[]
    for i,(name,raw,heat,seg,m) in enumerate(rows):
        y=.63+1.76*i
        for j,im in enumerate((raw,heat,seg)):
            ax=box(xs[j],y,1.67,1.67)
            ax.imshow(im,**(dict(cmap="inferno",vmin=0,vmax=1) if j==1 else {}))
            ax.set_axis_off()
            if j==0:
                ax.text(.04,.96,f"{i+1:02}",transform=ax.transAxes,va="top",color="white",
                        fontsize=7,weight="bold",bbox=dict(facecolor=INK,edgecolor="none",pad=2))
        x=xs[-1]
        label(x,y+.12,f"Sample {i+1:02}",8.5,color=TEAL,weight="bold")
        label(x,y+.38,"Candidate / green",7.5,color=GREY)
        ratio=m["candidate_to_green_pct"]
        label(x,y+.61,"N/A" if ratio is None else f"{ratio:,.2f}%",14,weight="bold")
        for dy,title,key in [(.89,"Regions > 80 px²","contours_gt80"),(1.11,"Candidate pixels","candidate_px")]:
            label(x,y+dy,title,7.3,color=GREY)
            label(7.25,y+dy,f"{m[key]:,}",7.5,ha="right",weight="bold")
        pct=m["candidate_frame_pct"]
        label(x,y+1.38,"Frame share",7.3,color=GREY)
        label(7.25,y+1.38,f"{pct:.2f}%",7.5,ha="right",weight="bold")
        bar=box(x,y+1.52,1.84,.065)
        bar.set_axis_off()
        for length,col in [(1,"#DEE8EB"),(pct/100,TEAL)]:
            bar.add_patch(Rectangle((0,0),length,1,color=col,lw=0))
        records.append(dict(sample=i+1,image=name,seed=seed,preview=preview,**m))
    y=.63+1.76*n
    label(.08,y+.14,"Smoothed mask",7.5,weight="bold")
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap="inferno"),
                    cax=box(1.33,y+.09,1.92,.09),orientation="horizontal",ticks=[0,.5,1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,pad=2,labelsize=7,colors=GREY)
    label(3.58,y+.14,"White outlines mark external contours > 80 px².",7.4)
    label(.08,y+.56,"Ratios use all candidate pixels. Frame share uses the entire image. Colour thresholds do not establish infection.",7,color=GREY)
    with stem.with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for ext in ("png","pdf","tiff"):
        options={"pil_kwargs":{"compression":"tiff_lzw"}} if ext=="tiff" else {}
        fig.savefig(stem.with_suffix("."+ext),dpi=600,**options)
    plt.close(fig)
    print("Saved PNG, PDF, TIFF and CSV:",stem)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,nargs="?",default=DEFAULT)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--names",nargs=3)
    parser.add_argument("--preview",action="store_true")
    a=parser.parse_args()
    generate(a.archive,a.out,a.seed,a.names,a.preview)
