"""Check or explicitly install pinned local models outside the source tree.

Examples: python setup_models.py --check; python setup_models.py --sam2 --dwpose --pose-depth
Existing Python/CUDA packages are reused. Pip writes only to the external deps.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import urllib.request

sys.dont_write_bytecode = True
SAM_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM_SHA = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
DW_COMMIT = "d1d465662312911017d76ad05380dc0cb69a1e3d"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
DW_BASE = f"https://raw.githubusercontent.com/IDEA-Research/DWPose/{DW_COMMIT}/"
DW_FILES = {
    "cv_ox_det.py": (DW_BASE + "ControlNet-v1-1-nightly/annotator/dwpose/cv_ox_det.py", "b1933540dbb564794ad2930b4d227cc97240b9f7295a3688e4e81328d7b8079b"),
    "cv_ox_pose.py": (DW_BASE + "ControlNet-v1-1-nightly/annotator/dwpose/cv_ox_pose.py", "055ea6ccb3be891733d2985b32a8c5a3236c68a1ec939fd1306d6f580981937f"),
    "yolox_l.onnx": ("https://huggingface.co/yzd-v/DWPose/resolve/f7c16a3/yolox_l.onnx", "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"),
    "dw-ll_ucoco_384.onnx": ("https://huggingface.co/yzd-v/DWPose/resolve/f7c16a3/dw-ll_ucoco_384.onnx", "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"),
}
SAM_DEPS = {"typing_extensions": "typing_extensions>=4.10", "filelock": "filelock>=3.13", "fsspec": "fsspec>=2024", "markupsafe": "MarkupSafe>=2.1", "jinja2": "Jinja2>=3.1", "mpmath": "mpmath==1.3.0", "sympy": "sympy==1.13.1", "setuptools": "setuptools>=69", "torch": "torch==2.5.1", "torchvision": "torchvision==0.20.1", "numpy": "numpy>=1.24.4", "PIL": "Pillow>=9.4", "tqdm": "tqdm>=4.66.1", "hydra": "hydra-core==1.3.2", "omegaconf": "omegaconf==2.3.0", "antlr4": "antlr4-python3-runtime==4.9.3", "yaml": "PyYAML>=6", "iopath": "iopath==0.1.10", "portalocker": "portalocker>=2", "packaging": "packaging>=23"}
DW_DEPS = {"numpy": "numpy>=1.24.4", "PIL": "Pillow>=9.4", "cv2": "opencv-python==4.10.0.84"}
CORE_DEPS = {"numpy": "numpy==1.26.4", "PIL": "Pillow>=10.4,<13", "scipy": "scipy==1.13.1", "skimage": "scikit-image==0.24.0", "imageio": "imageio==2.35.1", "tifffile": "tifffile==2024.9.20", "lazy_loader": "lazy-loader==0.4", "networkx": "networkx==3.3", "packaging": "packaging>=23"}
CORE_DEPS.update({"cv2": DW_DEPS["cv2"], "psutil": "psutil>=6,<8", "websocket": "websocket-client>=1.8,<2"})
if sys.platform == "win32":
    CORE_DEPS["win32gui"] = "pywin32>=306"
NOTICES = {
    "SAM2-LICENSE.txt": f"https://raw.githubusercontent.com/facebookresearch/sam2/{SAM_COMMIT}/LICENSE",
    "DWPose-LICENSE.txt": DW_BASE + "LICENSE",
    "YOLOX-LICENSE.txt": "https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/main/LICENSE",
    "DWPose-model-card.md": "https://huggingface.co/yzd-v/DWPose/raw/f7c16a3/README.md",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, url, expected=None):
    if path.is_file():
        if expected and sha256(path) != expected:
            raise ValueError("Existing file has wrong SHA256: " + path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, temporary)
    if expected and sha256(temporary) != expected:
        raise ValueError("Downloaded file has wrong SHA256: " + path.name)
    temporary.replace(path)


def dependency_state(requirements):
    result = {}
    for name in requirements:
        try:
            module = importlib.import_module(name)
            result[name] = {"available": True, "version": str(getattr(module, "__version__", "unreported"))}
        except ImportError as error:
            result[name] = {"available": False, "error": str(error)}
    return result


def check(root, sam=True, dw=True, pose_depth=False):
    requirements = {**(SAM_DEPS if sam else {}), **(DW_DEPS if dw else {}), **CORE_DEPS}
    dependencies = dependency_state(requirements)
    files = {}
    expected = ({"models/sam2.1_hiera_tiny.pt": SAM_SHA} if sam else {})
    if dw:
        expected.update({"models/dwpose/" + name: value[1] for name, value in DW_FILES.items()})
    if pose_depth:
        from petgen.source_depth import MODEL_FILENAME, MODEL_SHA256, import_estimator
        expected["models/pose-depth/" + MODEL_FILENAME] = MODEL_SHA256
        try:
            mp = import_estimator(root)
        except (ImportError, OSError) as error:
            dependencies["mediapipe"] = {"available": False, "error": str(error)}
        else:
            dependencies["mediapipe"] = {"available": True, "version": mp.__version__}
    for relative, digest in expected.items():
        path = root / relative
        files[relative] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        files[relative]["valid"] = files[relative]["sha256"] == digest
    source = {"required": sam, "valid": not sam}
    if sam:
        path = root / "vendor/sam2"
        git = shutil.which("git")
        if git is None:
            source["error"] = "Git is required to verify the optional SAM 2 source checkout"
        elif not (path / "sam2/build_sam.py").is_file():
            source["error"] = "SAM 2 source checkout is missing"
        else:
            proc = subprocess.run([git, "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
            commit = proc.stdout.strip()
            source.update(commit=commit, valid=proc.returncode == 0 and commit == SAM_COMMIT)
    tools = {name: {"available": shutil.which(name) is not None, "purpose": purpose} for name, purpose in {
        "git": "optional SAM 2 source checkout and verification", "ffmpeg": "optional video reference decoding",
        "ffprobe": "optional video reference timing", "node": "development JavaScript syntax checks"}.items()}
    return {"passed": all(x["available"] for x in dependencies.values()) and all(x["valid"] for x in files.values()) and source["valid"], "dependencies": dependencies, "files": files, "sam2_source": source, "external_tools": tools}


def setup(root, sam, dw, pose_depth=False):
    requirements = {**CORE_DEPS, **{name: value for name, value in SAM_DEPS.items() if name not in CORE_DEPS and sam}, **{name: value for name, value in DW_DEPS.items() if name not in CORE_DEPS and dw}}
    for name in requirements:
        record = dependency_state({name: requirements[name]})[name]
        if not record["available"]:
            # --no-deps avoids replacing an existing CUDA torch/torchvision pair.
            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(root / "deps"), "--no-deps", requirements[name]],
                           check=True, stdout=sys.stderr)
            site.addsitedir(str(root / "deps"))
            importlib.invalidate_caches()
    if sam:
        source = root / "vendor/sam2"
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--no-checkout", "https://github.com/facebookresearch/sam2.git", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "checkout", SAM_COMMIT], check=True)
        download(root / "models/sam2.1_hiera_tiny.pt", SAM_URL, SAM_SHA)
    if dw:
        cache = root / "models/dwpose"
        for name, (url, digest) in DW_FILES.items():
            download(cache / name, url, digest)
        provenance = {"upstreamCommit": DW_COMMIT, "sourceLicense": "Apache-2.0", "sources": {}, "models": {}, "modelCard": "https://huggingface.co/yzd-v/DWPose/blob/f7c16a3/README.md"}
        for name, (url, digest) in DW_FILES.items():
            provenance["sources" if name.endswith(".py") else "models"][name] = {"url": url, "sha256": digest}
        (cache / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    notices = {name: url for name, url in NOTICES.items() if (sam and name.startswith("SAM2")) or (dw and not name.startswith("SAM2"))}
    for name, url in notices.items():
        download(root / "licenses" / name, url)
    record = {"sam2Commit": SAM_COMMIT if sam else None, "sam2Checkpoint": {"url": SAM_URL, "sha256": SAM_SHA} if sam else None, "dwposeCommit": DW_COMMIT if dw else None, "notices": notices, "cudaExtensionBuilt": False}
    if sam or dw or not pose_depth:
        (root / "setup-provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if pose_depth:
        setup_pose_depth(root)


def setup_pose_depth(root):
    from petgen.source_depth import (
        MEDIAPIPE_VERSION, MODEL_FILENAME, MODEL_REVISION, MODEL_SHA256, MODEL_URL, import_estimator,
    )

    cache = root / "models" / "pose-depth"
    dependencies = cache / "deps"
    try:
        import_estimator(root)
    except (ImportError, OSError):
        optional = {"absl": "absl-py~=2.3", "flatbuffers": "flatbuffers~=25.9", "matplotlib": "matplotlib>=3.8,<4"}
        missing = [optional[name] for name, info in dependency_state(optional).items() if not info["available"]]
        install = [sys.executable, "-m", "pip", "install", "--target", str(dependencies), "--only-binary=:all:"]
        if missing:
            numeric = [CORE_DEPS["numpy"]] if optional["matplotlib"] in missing else []
            subprocess.run([*install, *missing, *numeric], check=True, stdout=sys.stderr)
        try:
            subprocess.run([*install, "--no-deps", "--upgrade", f"mediapipe=={MEDIAPIPE_VERSION}"],
                           check=True, stdout=sys.stderr)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"MediaPipe {MEDIAPIPE_VERSION} wheel could not be installed on "
                               f"{sys.platform} / Python {sys.version_info.major}.{sys.version_info.minor}.") from error
        importlib.invalidate_caches()
        import_estimator(root)
    download(cache / MODEL_FILENAME, MODEL_URL, MODEL_SHA256)
    license_url = "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/LICENSE"
    download(root / "licenses" / "MediaPipe-LICENSE.txt", license_url)
    (cache / "provenance.json").write_text(json.dumps({
        "estimatorVersion": MEDIAPIPE_VERSION,
        "model": {"url": MODEL_URL, "revision": MODEL_REVISION, "sha256": MODEL_SHA256},
        "license": {"id": "Apache-2.0", "notice": license_url},
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only dependencies, pinned commits and model hashes")
    parser.add_argument("--core", action="store_true", help="Install local image/geometry dependencies without downloading models")
    parser.add_argument("--sam2", action="store_true", help="Set up SAM 2.1 Tiny")
    parser.add_argument("--dwpose", action="store_true", help="Set up OpenCV DWPose; no ONNX Runtime required")
    parser.add_argument("--pose-depth", action="store_true", help="Set up optional MediaPipe Full body depth")
    args = parser.parse_args()
    if not (args.check or args.core or args.sam2 or args.dwpose or args.pose_depth):
        parser.error("Choose --check, --core, --sam2, --dwpose and/or --pose-depth")
    root = Path(os.environ["LOCALAPPDATA"]) / "CodexPetGenerator"
    sys.path.insert(0, str(root / "deps"))
    if (root / "deps").is_dir():
        site.addsitedir(str(root / "deps"))
    os.environ["SAM2_BUILD_CUDA"] = "0"
    sam, dw = args.sam2, args.dwpose
    if not (sam or dw or args.core or args.pose_depth):
        sam = dw = True
    if not args.check:
        if sam and shutil.which("git") is None:
            parser.error("Git is required for optional --sam2 setup")
        (root / "deps").mkdir(parents=True, exist_ok=True)
        setup(root, sam, dw, pose_depth=args.pose_depth)
    report = check(root, sam, dw, pose_depth=args.pose_depth)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
