"""Pascal (compute capability 6.x) code generation and CUDA tool lookup.

The compile tests need no GPU: they compile to PTX for an explicit GPUTarget and assemble with a CUDA 12 ptxas
(CUDA 13 has no sm_61). They are skipped when no CUDA 12 ptxas is found ($CUDA_HOME/bin, PATH, /usr/local/cuda/bin).
"""

import os
import re
import shutil
import stat
import subprocess
import tempfile

import pytest

import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ptxas_release(path):
    try:
        out = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT).decode()
    except (subprocess.SubprocessError, OSError):
        return None
    m = re.search(r"release (\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _sm61_ptxas():
    """A ptxas that can assemble sm_61 (CUDA 12.x or older), or None."""
    candidates = []
    if os.environ.get("CUDA_HOME"):
        candidates.append(os.path.join(os.environ["CUDA_HOME"], "bin", "ptxas"))
    candidates += [shutil.which("ptxas"), "/usr/local/cuda/bin/ptxas"]
    for path in candidates:
        if path and os.path.exists(path):
            release = _ptxas_release(path)
            if release is not None and release[0] < 13:
                return path
    return None


SM61_PTXAS = _sm61_ptxas()
requires_sm61_ptxas = pytest.mark.skipif(SM61_PTXAS is None, reason="needs a CUDA 12 (or older) ptxas")


@pytest.fixture
def sm61_ptxas(monkeypatch, fresh_triton_cache):
    # Triton's own cubin stage must use the same sm_61-capable ptxas (a bundled CUDA 13 ptxas has no sm_61).
    monkeypatch.setenv("TRITON_PTXAS_PATH", SM61_PTXAS)
    return SM61_PTXAS


def _compile_ptx(fn, signature, capability, attrs=None):
    src = ASTSource(fn=fn, signature=signature, constexprs={}, attrs=attrs)
    return triton.compile(src, target=GPUTarget("cuda", capability, 32)).asm["ptx"]


def _ptxas_accepts(ptxas, ptx, arch):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "k.ptx")
        with open(src, "w") as f:
            f.write(ptx)
        proc = subprocess.run(
            [ptxas, f"-arch={arch}", src, "-o", os.path.join(tmp, "k.cubin")], capture_output=True, text=True)
    assert proc.returncode == 0, f"ptxas -arch={arch} rejected the PTX:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _evict_kernel(src, dst):
    idx = tl.arange(0, 128)
    a = tl.load(src + idx, eviction_policy="evict_first")
    b = tl.load(src + 128 + idx, eviction_policy="evict_last")
    tl.store(dst + idx, a + b, eviction_policy="evict_last")
    tl.store(dst + 128 + idx, a, eviction_policy="evict_first")


EVICT_SIG = {"src": "*fp32", "dst": "*fp32"}


@triton.jit
def _scalar_fp16_atomic_add_kernel(ptr):
    tl.atomic_add(ptr, 1.0)


@triton.jit
def _i16_atomic_cas_kernel(ptr, cmp, val):
    tl.atomic_cas(ptr, cmp, val)


@triton.jit
def _fp16x2_atomic_add_kernel(ptr, val_ptr):
    # 256 elements over 4 warps: two contiguous fp16 per thread, so the add packs to f16x2
    idx = tl.arange(0, 256)
    tl.atomic_add(ptr + idx, tl.load(val_ptr + idx))


@triton.jit
def _i32_atomic_add_kernel(ptr, val_ptr):
    idx = tl.arange(0, 128)
    tl.atomic_add(ptr + idx, tl.load(val_ptr + idx))


# ---------------------------------------------------------------------------
# Eviction hints (L1::evict_* is sm_70+)
# ---------------------------------------------------------------------------


@requires_sm61_ptxas
def test_sm61_drops_l1_eviction_hints(sm61_ptxas):
    ptx = _compile_ptx(_evict_kernel, EVICT_SIG, 61)
    assert ".target sm_61" in ptx
    assert "L1::evict" not in ptx
    assert "L2::cache_hint" not in ptx
    _ptxas_accepts(sm61_ptxas, ptx, "sm_61")


@requires_sm61_ptxas
def test_sm80_keeps_l1_eviction_hints(sm61_ptxas):
    ptx = _compile_ptx(_evict_kernel, EVICT_SIG, 80)
    assert "ld.global.L1::evict_first" in ptx
    assert "ld.global.L1::evict_last" in ptx
    assert "st.global.L1::evict_first" in ptx
    assert "st.global.L1::evict_last" in ptx
    _ptxas_accepts(sm61_ptxas, ptx, "sm_80")


# ---------------------------------------------------------------------------
# Atomics
# ---------------------------------------------------------------------------


@requires_sm61_ptxas
@pytest.mark.parametrize("fn, signature", [
    (_scalar_fp16_atomic_add_kernel, {"ptr": "*fp16"}),
    (_i16_atomic_cas_kernel, {"ptr": "*i16", "cmp": "i16", "val": "i16"}),
])
def test_sm61_16bit_atomics_are_a_compile_error(sm61_ptxas, capfd, fn, signature):
    with pytest.raises(Exception):
        _compile_ptx(fn, signature, 61)
    # MLIR diagnostics go to the process's stderr.
    assert "requires compute capability 7.0 or newer" in capfd.readouterr().err


@requires_sm61_ptxas
def test_sm61_packed_fp16x2_atomic_add(sm61_ptxas):
    attrs = {(0, ): [["tt.divisibility", 16]], (1, ): [["tt.divisibility", 16]]}
    ptx = _compile_ptx(_fp16x2_atomic_add_kernel, {"ptr": "*fp16", "val_ptr": "*fp16"}, 61, attrs=attrs)
    assert "add.noftz.f16x2" in ptx
    assert not re.search(r"add\.noftz\.f16\s", ptx)
    _ptxas_accepts(sm61_ptxas, ptx, "sm_61")


@requires_sm61_ptxas
def test_sm61_i32_atomic_add_uses_legacy_ordering(sm61_ptxas):
    ptx = _compile_ptx(_i32_atomic_add_kernel, {"ptr": "*i32", "val_ptr": "*i32"}, 61)
    assert re.search(r"atom\.global\.gpu\.add\.u32", ptx)
    assert ".acq_rel" not in ptx
    assert "membar.gl" in ptx
    _ptxas_accepts(sm61_ptxas, ptx, "sm_61")


# ---------------------------------------------------------------------------
# NVIDIA tool lookup (no GPU, no real CUDA toolkit: fake ptxas scripts)
# ---------------------------------------------------------------------------


def _fake_tool(directory, release, exit_code=0, executable=True):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "ptxas")
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V{release}.0'\nexit {exit_code}\n")
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR if executable else mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    return path


def _tool(tmp_path, bundled=None):
    tool = knobs.env_nvidia_tool("ptxas")
    # A package without bundled NVIDIA tools, unless a bundled fake is given.
    tool.default_path = bundled or str(tmp_path / "not-bundled" / "ptxas")
    return tool


@pytest.fixture
def tool_env(tmp_path, monkeypatch):
    for var in ("TRITON_PTXAS_PATH", "CUDA_HOME", "CUDA_PATH"):
        monkeypatch.delenv(var, raising=False)
    # Only the test's directory on PATH, so a real ptxas on the host cannot be picked up (the fake tools are
    # /bin/sh scripts and need nothing from PATH).
    path_dir = tmp_path / "on_path"
    monkeypatch.setenv("PATH", str(path_dir))
    return path_dir


def test_tool_lookup_cuda_home_before_path(tmp_path, monkeypatch, tool_env):
    _fake_tool(tool_env, "13.0")
    home = _fake_tool(tmp_path / "cuda_home" / "bin", "12.4")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    tool = _tool(tmp_path).get()
    assert (tool.path, tool.version) == (home, "12.4")


def test_tool_lookup_cuda_path_before_path(tmp_path, monkeypatch, tool_env):
    _fake_tool(tool_env, "13.0")
    cuda_path = _fake_tool(tmp_path / "cuda_path" / "bin", "12.6")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda_path"))
    assert _tool(tmp_path).get().path == cuda_path


def test_tool_lookup_cuda_home_before_cuda_path(tmp_path, monkeypatch, tool_env):
    home = _fake_tool(tmp_path / "cuda_home" / "bin", "12.4")
    _fake_tool(tmp_path / "cuda_path" / "bin", "12.6")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda_path"))
    assert _tool(tmp_path).get().path == home


def test_tool_lookup_path(tmp_path, tool_env):
    on_path = _fake_tool(tool_env, "12.4")
    assert _tool(tmp_path).get().path == on_path


def test_tool_lookup_explicit_override_first(tmp_path, monkeypatch, tool_env):
    _fake_tool(tool_env, "12.4")
    _fake_tool(tmp_path / "cuda_home" / "bin", "12.4")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    override = _fake_tool(tmp_path / "override", "12.8")
    monkeypatch.setenv("TRITON_PTXAS_PATH", override)
    assert _tool(tmp_path).get().path == override


@pytest.mark.parametrize("broken", ["not-executable", "fails", "bad-binary"])
def test_tool_lookup_broken_candidate_falls_through(tmp_path, monkeypatch, tool_env, broken):
    home_bin = tmp_path / "cuda_home" / "bin"
    if broken == "not-executable":
        bad = _fake_tool(home_bin, "12.4", executable=False)  # PermissionError
    elif broken == "fails":
        bad = _fake_tool(home_bin, "12.4", exit_code=1)  # CalledProcessError
    else:
        os.makedirs(home_bin)
        bad = str(home_bin / "ptxas")
        with open(bad, "wb") as f:
            f.write(b"\x00\x01not an executable\x02")
        os.chmod(bad, 0o755)  # OSError: Exec format error
    assert knobs.NvidiaTool.from_path(bad) is None
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    cuda_path = _fake_tool(tmp_path / "cuda_path" / "bin", "12.4")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda_path"))
    assert _tool(tmp_path).get().path == cuda_path


def test_tool_lookup_bundled_unchanged(tmp_path, monkeypatch, tool_env):
    # A package that bundles the tool keeps using it, whatever CUDA_HOME and PATH say.
    bundled = _fake_tool(tmp_path / "bundled", "12.9")
    _fake_tool(tool_env, "12.4")
    _fake_tool(tmp_path / "cuda_home" / "bin", "12.4")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    assert _tool(tmp_path, bundled=bundled).get().path == bundled


# ---------------------------------------------------------------------------
# CUDA headers for the launcher stub: resolved lazily, actionable error
# ---------------------------------------------------------------------------


def test_cuda_include_dirs_lazy_and_actionable(tmp_path, monkeypatch):
    from triton.backends.nvidia import driver

    monkeypatch.setattr(driver, "dirname", str(tmp_path / "package"))  # no bundled cuda.h
    monkeypatch.delenv("TRITON_CUDA_INCLUDE_DIR", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    inc = tmp_path / "cuda_home" / "include"
    inc.mkdir(parents=True)
    (inc / "cuda.h").write_text("")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda_home"))
    driver.cuda_include_dirs.cache_clear()
    try:
        # The environment at first use counts, not the one at import.
        assert driver.cuda_include_dirs() == [str(inc)]
        assert driver.include_dirs == [str(inc)]

        driver.cuda_include_dirs.cache_clear()
        real_exists = os.path.exists
        monkeypatch.setattr(driver.os.path, "exists", lambda p: str(p).startswith(str(tmp_path)) and real_exists(p))
        monkeypatch.setenv("CUDA_HOME", str(tmp_path / "missing"))
        with pytest.raises(RuntimeError, match="CUDA_HOME") as e:
            driver.cuda_include_dirs()
        assert str(tmp_path / "missing" / "include") in str(e.value)
    finally:
        driver.cuda_include_dirs.cache_clear()
