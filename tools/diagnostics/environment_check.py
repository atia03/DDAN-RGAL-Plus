import importlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import traceback
import warnings
import winreg
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[2]
os.chdir(root)
if Path(sys.prefix).name != "ddan_rgal" or not __debug__:
    raise RuntimeError("Use ddan_rgal without optimization")
if sys.path[0] == str(Path(__file__).parent):
    sys.path.pop(0)
os.environ.update(MPLBACKEND="Agg", NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1")
base = Path("artifacts/environment")
os.environ.setdefault("NUMBA_CACHE_DIR", str(root / base / "numba-cache"))
reports = Path("reports/reproducibility/environment")
results = {}
messages = [
    "VS Code previously selected cwgan. Verify the active selection after reload.",
    "OpenCV and headless OpenCV share cv2. Keep both versions aligned for Albumentations.",
    "Kaggle import only. Authentication was not tested.",
]
outputs = []


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, default=str)
    path.write_text(data + "\n", encoding="utf8")
    outputs.append(str(path))


def run(name, func):
    print(name, flush=True)
    with warnings.catch_warnings(record=True) as caught:
        try:
            results[name] = {"passed": True, "value": func()}
        except (Exception, SystemExit):
            results[name] = {"passed": False, "error": traceback.format_exc()}
            print(results[name]["error"])
        messages.extend(str(item.message) for item in caught)
    return results[name].get("value")


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def diagnostic(name, method, *args):
    spec = importlib.util.spec_from_file_location(
        name,
        Path(__file__).parent / name / (name.removesuffix("runtime") + "_check.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, method)(*args)


def numerical():
    import numpy as np
    from scipy.linalg import solve

    np.testing.assert_allclose(solve(np.diag([2.0, 4.0]), [4.0, 12.0]), [2.0, 3.0])


def image():
    import cv2
    import numpy as np

    x = cv2.cvtColor(np.full((8, 8, 3), 77, np.uint8), cv2.COLOR_BGR2GRAY)
    assert x.shape == (8, 8) and (x == 77).all()


def excel():
    import openpyxl
    import xlsxwriter

    stream = io.BytesIO()
    with xlsxwriter.Workbook(stream) as book:
        book.add_worksheet().write(0, 0, 42)
    stream.seek(0)
    assert openpyxl.load_workbook(stream).active["A1"].value == 42


def plot():
    from matplotlib.figure import Figure

    fig = Figure()
    fig.subplots().plot([0, 1])
    stream = io.BytesIO()
    fig.savefig(stream, format="png")
    assert stream.getvalue().startswith(b"\x89PNG")


def memory():
    import psutil

    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return dict(
        model=name,
        physical=psutil.cpu_count(False),
        logical=os.cpu_count(),
        ram=psutil.virtual_memory()._asdict(),
    )


def normalize(name):
    return re.sub("[-_.]+", "-", name.lower())


def load(name):
    if name == "kaggle":
        subprocess.run(
            [sys.executable, "-Is", "-c", "import kaggle"],
            check=True,
            env=dict(os.environ, KAGGLE_USERNAME="offline", KAGGLE_KEY="offline"),
        )
        return "Offline import with placeholder credentials only"
    module = importlib.import_module(aliases.get(name, name.replace("-", "_")))
    return module.__name__


aliases = dict(
    zip(
        "Pillow scikit-image scikit-learn opencv-python umap-learn POT grad-cam SciencePlots adjustText ImageHash PyYAML nvidia-ml-py hydra-core ipython python-dotenv jupyter".split(),
        "PIL skimage sklearn cv2 umap ot pytorch_grad_cam scienceplots adjustText imagehash yaml pynvml hydra IPython dotenv jupyter".split(),
    )
)
aliases["pip-tools"] = "piptools"
distributions = [d for d in md.distributions() if d.name]
packages = {normalize(d.name): d.version for d in distributions}
results["unique distributions"] = dict(passed=len(distributions) == len(packages))
write(base / "dependencies/installed_packages.json", packages)
core = ["torch", "torchvision", "torchaudio"] + (
    base / "research.in"
).read_text().split()
dev = (base / "dev.in").read_text().split()
run("Python", lambda: command(sys.executable, "-V"))
cpu = run("CPU memory", memory)
gpu = run(
    "CUDA allocation, matrix multiplication and release",
    lambda: diagnostic("cuda", "check"),
)
run("FP16 AMP", lambda: diagnostic("cuda", "amp"))
for fn in ("network", "dropout", "seed"):
    run(fn, lambda: diagnostic("pytorch", fn))
for model in ("efficientnet_b0", "resnet50"):
    run(model, lambda: diagnostic("pytorch", "initialize", model))
run("ONNX export, CPU inference and INT8", lambda: diagnostic("onnxruntime", "check"))
for test in (numerical, image, excel, plot):
    run(test.__name__, test)
for name in core + dev:
    run("import " + name, lambda: load(name))
check = subprocess.run(
    [sys.executable, "-s", "-m", "pip", "check"], capture_output=True, text=True
)
results["pip check"] = dict(
    passed=check.returncode == 0, output=check.stdout + check.stderr
)
hardware = dict(
    cpu=cpu,
    gpu=gpu,
    driver=command(
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.free",
        "--format=csv",
    ),
    driver_cuda=command("nvidia-smi").splitlines()[2],
    disk={
        str(p): shutil.disk_usage(p)._asdict()
        for p in {root.anchor, Path(sys.prefix).anchor}
    },
)
software = dict(
    python=sys.version,
    executable=sys.executable,
    windows=platform.win32_ver(),
    windows_build=sys.getwindowsversion().build,
    nvcc=shutil.which("nvcc"),
    prior_vscode="cwgan",
    prior_shell="Anaconda base 3.13.9",
    conda_envs={},
)
for folder in Path(sys.prefix).parent.iterdir():
    if (folder / "python.exe").exists():
        software["conda_envs"][folder.name] = [
            p.name for p in (folder / "Lib/site-packages").glob("torch*.dist-info")
        ]
write(base / "hardware/hardware_information.json", hardware)
write(base / "software/software_information.json", software)
write(
    "logs/system/gpu/gpu_diagnostics.log",
    dict(hardware=hardware["driver"], tests=list(results.items())[3:8]),
)
write("logs/system/cpu/cpu_diagnostics.log", cpu)
failed = {k: v for k, v in results.items() if not v["passed"]}
write(
    "logs/system/errors/dependency_errors.log",
    dict(failed=failed, warnings=messages, pip=results["pip check"]),
)
index = "--extra-index-url https://download.pytorch.org/whl/cu128"


def pins(names):
    return "\n".join(n + "==" + packages[normalize(n)] for n in names)


if all(normalize(n) in packages for n in core + dev):
    write(
        "requirements.txt",
        index + "\n" + pins(core + ["kagglesdk", "opencv-python-headless"]),
    )
    write("requirements-dev.txt", "-r requirements.txt\n" + pins(dev))
    write("requirements-lock.txt", index + "\n" + pins(sorted(packages)))
    write(
        "environment.yml",
        "name: ddan_rgal\nchannels: [defaults]\ndependencies:\n  - python="
        + platform.python_version()
        + "\n  - pip\n  - pip:\n      - -r requirements-lock.txt",
    )
import yaml

for dest, data in [
    (
        "base/environment/environment",
        dict(
            name="ddan_rgal",
            python=sys.executable,
            version=platform.python_version(),
            device="cuda" if gpu else None,
            onnx_provider="CPUExecutionProvider",
        ),
    ),
    ("hardware/gpu/gpu_config", gpu),
    ("hardware/cpu/cpu_config", cpu),
]:
    write("configs/" + dest + ".yaml", yaml.safe_dump(data))
summary = dict(
    time=datetime.now().astimezone().isoformat(),
    root=str(root),
    environment="ddan_rgal",
    executable=sys.executable,
    python=platform.python_version(),
    torch=packages.get("torch"),
    torchvision=packages.get("torchvision"),
    gpu=gpu,
    onnxruntime=packages.get("onnxruntime"),
    providers=getattr(
        sys.modules.get("onnxruntime"), "get_available_providers", lambda: []
    )(),
    packages=len(packages),
    tests=len(results),
    passed=len(results) - len(failed),
    failed=list(failed),
    dependencies=results["pip check"],
    files=outputs
    + [
        ".vscode/settings.json",
        ".vscode/tasks.json",
        str(reports / "environment_verification.json"),
        str(reports / "environment_verification.txt"),
    ]
    + [str(p) for p in Path("tools/diagnostics").rglob("*_check.py")],
    ready=not failed,
)
report = dict(
    summary=summary,
    tests=results,
    warnings=messages,
    packages=packages,
    hardware=hardware,
    software=software,
)
for ext in ("json", "txt"):
    write(reports / ("environment_verification." + ext), report)
print(json.dumps(summary, indent=2))
sys.exit(int(bool(failed)))

