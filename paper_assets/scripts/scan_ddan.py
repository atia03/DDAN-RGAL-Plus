"""Python 3.9+. Run directly or use %run scan_ddan.py in Jupyter."""
import ast, csv, json, os, stat, sys, tempfile
from collections import Counter
from pathlib import Path

DEFAULT = Path(r"D:\Plant desices new paper\DDAN_RGAL_Core_Engine")
GROUPS = {
    "Python":"py pyw pyi", "Notebook":"ipynb", "Model or weights":"pt pth ckpt onnx h5 keras tflite safetensors pb engine",
    "Array":"npy npz mat", "Serialized":"pkl pickle joblib", "Image":"jpg jpeg png webp bmp tif tiff gif svg",
    "Table":"csv tsv xlsx xls parquet feather", "Structured data":"json jsonl xml geojson",
    "Configuration":"yaml yml ini cfg toml env", "Archive":"zip gz tar rar 7z",
    "Compiled":"pyc pyd dll so exe o obj", "Document":"md txt pdf docx rst",
    "Log":"log", "Source":"cpp c h cu js sh bat ps1", "Database":"db sqlite sqlite3"
}
TYPES = {'.'+e:k for k,v in GROUPS.items() for e in v.split()}

def inspect_file(p, size):
    ext = p.suffix.lower()
    kind = TYPES.get(ext, "Unknown")
    if not size:
        return kind, "EMPTY"
    with p.open("rb") as f:
        b = f.read(min(size, 1024*1024 if ext in ('.py','.json','.ipynb') else 8192))
    for magic, label in [(b'\xff\xd8\xff','JPEG'),(b'\x89PNG','PNG'),(b'GIF8','GIF'),
                         (b'PK\x03\x04','ZIP container'),(b'\x93NUMPY','NumPy'),
                         (b'%PDF','PDF'),(b'\x89HDF','HDF5'),(b'SQLite format','SQLite')]:
        if b.startswith(magic):
            return kind, label+' signature'
    if b'\0' in b:
        return kind, 'Binary sample'
    try:
        s = b.decode('utf-8-sig')
    except UnicodeError:
        return kind, 'Binary or non-UTF-8 sample'
    if size == len(b) and not s.strip():
        return kind, 'Whitespace only'
    if ext in ('.csv','.tsv'):
        fields = next(csv.reader(s.splitlines(), delimiter=',' if ext=='.csv' else '\t'), [])
        return kind, 'First row (sample): '+', '.join(fields[:20])[:300]
    if ext=='.py' and size==len(b):
        tree = ast.parse(s)
        names = [n.name for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
        return kind, 'Top-level definitions: '+(', '.join(names[:30]) or 'none')
    if ext in ('.json','.ipynb') and size==len(b):
        x = json.loads(s)
        if ext=='.ipynb' and isinstance(x,dict):
            return kind, f"{len(x.get('cells',[]))} notebook cells"
        return kind, ('Keys: '+', '.join(list(x)[:20])[:300] if isinstance(x,dict)
                      else f'{len(x)} entries' if isinstance(x,list) else type(x).__name__)
    if ext in ('.yaml','.yml'):
        return kind, 'Possible keys: '+', '.join(line.split(':')[0] for line in s.splitlines()
            if ':' in line and not line.startswith((' ','#','-')))[:300]
    return kind, 'UTF-8 text sample' + (' (partial)' if size>len(b) else '')

def scan(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Check the project folder spelling: {root}')
    out = Path(tempfile.mkdtemp(prefix='DDAN_report_',dir=root.parent))
    errors, totals = [], {}
    def safe(value):
        return "'"+value if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')) else value
    with (out/'files.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Relative path','Bytes','Extension','Likely type','Content check'])
        for folder, dirs, files in os.walk(root,onerror=lambda e: errors.append(str(e))):
            base = Path(folder)
            totals[base] = [0,Counter(),Counter()]
            for name in sorted(dirs+files):
                p = base/name
                try:
                    st = p.lstat()
                    if stat.S_ISLNK(st.st_mode) or getattr(st,'st_file_attributes',0)&1024:
                        errors.append(f'Skipped link or reparse point: {p}')
                        if name in dirs:
                            dirs.remove(name)
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    size = st.st_size
                    ext = p.suffix.lower() or '(none)'
                    try:
                        kind, detail = inspect_file(p,size)
                    except Exception as exc:
                        kind, detail = TYPES.get(ext,'Unknown'), 'Check failed: '+type(exc).__name__
                        errors.append(f'{p}: {exc}')
                    writer.writerow(map(safe,[str(p.relative_to(root)),size,ext,kind,detail]))
                    row = totals[base]
                    row[0] += size
                    row[1][kind] += 1
                    row[2][ext] += 1
                except OSError as exc:
                    errors.append(str(exc))
                    if name in dirs:
                        dirs.remove(name)
    for p in reversed(list(totals)):
        if p != root:
            parent = totals[p.parent]
            parent[0] += totals[p][0]
            for i in (1,2):
                parent[i].update(totals[p][i])
    def counts(c):
        return ', '.join(f'{k} ({n})' for k,n in c.most_common())
    with (out/'folders.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['Folder including descendants','Files','Bytes','Types','Extensions'])
        for p,(size,kinds,extensions) in sorted(totals.items()):
            rel = p.relative_to(root)
            n = sum(kinds.values())
            w.writerow(map(safe,[str(rel),n,size,counts(kinds),counts(extensions)]))
            if len(rel.parts)<=1:
                print(f'{rel} | {n} files | {size/1048576:.2f} MiB | {counts(kinds)}')
    (out/'issues.txt').write_text('\n'.join(errors) or 'No scan errors.',encoding='utf-8')
    print(f'{len(errors)} issues. Reports saved in {out}')
    return out

if __name__=='__main__':
    scan(sys.argv[1] if len(sys.argv)>1 else DEFAULT)
