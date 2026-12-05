"""Remove the NVIDIA CUDA components that the CUDA Toolkit EULA does not list as redistributable from a built
Triton wheel, so the wheel can be published. The patched Triton then uses the system CUDA toolkit's ptxas,
cuobjdump, nvdisasm and headers (see PASCAL.md).

Kept (listed in Attachment A of the CUDA EULA): libdevice.10.bc and the CUPTI shared library (libcupti.so*).
Removed: backends/nvidia/bin/* (ptxas, ptxas-blackwell, cuobjdump, nvdisasm), backends/nvidia/include/*
(CUDA and CUPTI headers), and the other CUPTI-directory libraries (libnvperf_*, libcheckpoint, libpcsamplingutil,
libcupti_static.a).
Added: THIRD_PARTY_NOTICES.txt (from the repository root) in the wheel's .dist-info directory, stating that the kept
NVIDIA files are governed by the CUDA Toolkit EULA, not by Triton's MIT licence. `wheel pack` lists it in RECORD; the
packed wheel's RECORD entry is checked against the file's sha256 and size.

Usage: python strip_nvidia_components.py IN.whl OUT_DIR   (needs the `wheel` package)
"""

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

KEEP_CUPTI = ("libcupti.so", )
NOTICES = "THIRD_PARTY_NOTICES.txt"
NOTICES_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", NOTICES)


def _check_record(wheel: str, arcname: str, data: bytes) -> None:
    # RECORD lines are "path,sha256=<urlsafe b64, no padding>,size" (wheel spec).
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    expected = f"{arcname},sha256={digest},{len(data)}"
    with zipfile.ZipFile(wheel) as zf:
        if zf.read(arcname) != data:
            raise RuntimeError(f"{wheel}: {arcname} content differs from the source notice")
        (record, ) = [n for n in zf.namelist() if n.endswith(".dist-info/RECORD")]
        lines = zf.read(record).decode().splitlines()
    if expected not in lines:
        raise RuntimeError(f"{wheel}: RECORD has no entry {expected!r}")


def main(wheel: str, out_dir: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "wheel", "unpack", "-d", tmp, wheel], check=True)
        (root, ) = [os.path.join(tmp, d) for d in os.listdir(tmp)]
        nv = os.path.join(root, "triton", "backends", "nvidia")
        removed = []
        for sub in ("bin", "include"):
            path = os.path.join(nv, sub)
            if os.path.isdir(path):
                removed.append(sub + "/")
                shutil.rmtree(path)
        cupti = os.path.join(nv, "lib", "cupti")
        for name in sorted(os.listdir(cupti)) if os.path.isdir(cupti) else []:
            if not name.startswith(KEEP_CUPTI):
                removed.append("lib/cupti/" + name)
                os.remove(os.path.join(cupti, name))
        (dist_info, ) = [d for d in os.listdir(root) if d.endswith(".dist-info")]
        with open(NOTICES_SRC, "rb") as f:
            notices = f.read()
        with open(os.path.join(root, dist_info, NOTICES), "wb") as f:
            f.write(notices)
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([sys.executable, "-m", "wheel", "pack", "-d", out_dir, root], check=True)
        packed = os.path.join(out_dir, os.path.basename(wheel))
        _check_record(packed, f"{dist_info}/{NOTICES}", notices)
        print("removed:", ", ".join(removed))
        print("added:", f"{dist_info}/{NOTICES}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
