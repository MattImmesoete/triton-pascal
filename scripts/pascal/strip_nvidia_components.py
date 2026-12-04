"""Remove the NVIDIA CUDA components that the CUDA Toolkit EULA does not list as redistributable from a built
Triton wheel, so the wheel can be published. The patched Triton then uses the system CUDA toolkit's ptxas,
cuobjdump, nvdisasm and headers (see PASCAL.md).

Kept (listed in Attachment A of the CUDA EULA): libdevice.10.bc and the CUPTI shared library (libcupti.so*).
Removed: backends/nvidia/bin/* (ptxas, ptxas-blackwell, cuobjdump, nvdisasm), backends/nvidia/include/*
(CUDA and CUPTI headers), and the other CUPTI-directory libraries (libnvperf_*, libcheckpoint, libpcsamplingutil,
libcupti_static.a).

Usage: python strip_nvidia_components.py IN.whl OUT_DIR   (needs the `wheel` package)
"""

import os
import shutil
import subprocess
import sys
import tempfile

KEEP_CUPTI = ("libcupti.so",)


def main(wheel: str, out_dir: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "wheel", "unpack", "-d", tmp, wheel], check=True)
        (root,) = [os.path.join(tmp, d) for d in os.listdir(tmp)]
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
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([sys.executable, "-m", "wheel", "pack", "-d", out_dir, root], check=True)
        print("removed:", ", ".join(removed))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
