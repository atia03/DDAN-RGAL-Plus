from pathlib import Path
import hashlib,json,requests,concurrent.futures

ROOT=Path("artifacts/pretrained")
URLS={"b0":"https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth","resnet":"https://download.pytorch.org/models/resnet50-11ad3fa6.pth","dino":"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"}

def fetch(name):
    url=URLS[name]
    path=ROOT/(name+".pth")
    if not path.exists():
        tmp=path.with_suffix(".part")
        with requests.get(url,stream=True,timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1048576):f.write(chunk)
        if tmp.stat().st_size<10000000:raise ValueError("short download")
        tmp.rename(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if name!="dino" and not digest.startswith(url[-12:-4]):raise ValueError(name)
    print(name,digest,flush=True)
    return dict(url=url,sha256=digest,bytes=path.stat().st_size)

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        (ROOT/"sources.json").write_text(json.dumps(dict(zip(URLS,pool.map(fetch,URLS))),indent=2))
