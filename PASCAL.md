# Triton for Pascal GPUs (unofficial fork)

This is Triton v3.7.1 (upstream tag `v3.7.1`, commit `f797708`) plus the changes below for NVIDIA Pascal GPUs
(compute capability 6.1: Tesla P40, GTX 10-series, Titan Xp). It exists for
[vLLM for Pascal](https://github.com/MattImmesoete/pascal-compatible-vllm). It is not affiliated with or endorsed by the
Triton project.

## The changes

1. **Pascal: lower AtomicRMW using legacy memory ordering.** Pre-Volta GPUs have no PTX memory consistency model, so
   `ptxas` rejects the `.acquire/.release/.acq_rel/.relaxed` qualifiers and `fence.*` that Triton emits for every atomic
   on sm_61. For compute capability below 7.0 the qualifier is dropped and the atomic is bracketed with legacy `membar`
   instructions where ordering was requested. Compute capability 7.0 and newer are untouched (generated PTX for sm_86
   is byte-identical to stock Triton).
2. **Use the system CUDA toolkit when NVIDIA components are not bundled.** The release wheel leaves out the parts of
   NVIDIA's CUDA Toolkit that its EULA does not list as redistributable. `ptxas`, `cuobjdump` and `nvdisasm` are then
   looked up in this order: `TRITON_PTXAS_PATH` (and the other `TRITON_<TOOL>_PATH` variables), `$CUDA_HOME/bin`,
   `$CUDA_PATH/bin`, `PATH`, `/usr/local/cuda/bin`. A candidate that is missing, not executable or fails
   `--version` is skipped. `cuda.h` is looked up, when the launcher stub is first built (not at import), under
   `$TRITON_CUDA_INCLUDE_DIR`, `$CUDA_HOME/include`, `$CUDA_PATH/include`, `/usr/local/cuda/include` and
   `/usr/include`; if none has it, the error names `CUDA_HOME` and the searched paths. A wheel that bundles the tools
   and headers uses them, as stock Triton does. Point `CUDA_HOME` at a CUDA 12 toolkit: CUDA 13 has no sm_61.
3. **L1 eviction hints are dropped below sm_70.** `eviction_policy="evict_first"/"evict_last"` emits
   `L1::evict_*`, which `ptxas` accepts only for sm_70 and newer. Below that the hint is left out (the L2 policy was
   already limited to sm_80+). It is a cache hint, so results do not change.
4. **16-bit atomics that Pascal cannot execute are a compile error.** `tl.atomic_cas` on 16-bit elements and scalar
   fp16 `tl.atomic_add` need sm_70 (`atom.cas.b16`, `atom.add.noftz.f16`). On compute capability below 7.0 they
   now fail to compile with "... requires compute capability 7.0 or newer" instead of failing in `ptxas`. The packed
   fp16x2 add is kept: `ptxas` accepts it for sm_61. It needs at least two contiguous, 4-byte-aligned fp16 elements per
   thread (for example 256 elements with 4 warps); with one element per thread the add is scalar and is the compile
   error above. The error text is printed to stderr; the Python exception says `PassManager::run failed`.

Changes 1, 3 and 4 are conditioned on compute capability below 7.0; the sm_70+ code paths are unchanged.
Tests: `python/test/unit/cuda/test_pascal.py` (no GPU needed; the compile tests need a CUDA 12 `ptxas`).

## Install

Download the wheel from this repository's Releases page (Linux x86-64, CPython 3.12) and install it after torch:

```bash
pip install --no-deps --force-reinstall triton-3.7.1-cp312-cp312-linux_x86_64.whl
```

The wheel reports version `3.7.1`, like the stock wheel; vLLM for Pascal identifies the patched build by the hashes of
its binaries (`python -m vllm.utils.pascal_triton`). A CUDA 12 toolkit (tested: 12.4) must be installed: it provides
`ptxas` and the CUDA headers (see change 2).

## What the wheel contains from NVIDIA

`libdevice.10.bc` and the CUPTI shared library (`libcupti.so`), both listed as redistributable in Attachment A of the
[CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) and governed by it. `ptxas`, `ptxas-blackwell`,
`cuobjdump`, `nvdisasm`, the CUDA and CUPTI headers and the other CUPTI libraries are removed
(`scripts/pascal/strip_nvidia_components.py`). Triton itself is MIT-licensed (`LICENSE`).
[`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) records this; the strip script copies it into the wheel's
`.dist-info/` directory and lists it in `RECORD`.

## Building from source

Build from the `release/3.7.1-pascal` branch: `setup.py` appends `+git<hash>` to the version on any branch whose name
does not start with `release`.

```bash
git clone -b release/3.7.1-pascal https://github.com/MattImmesoete/triton-pascal.git && cd triton-pascal
pip install -r python/requirements.txt   # build requirements (cmake, ninja, pybind11, ...)
pip wheel . --no-build-isolation -w dist  # downloads Triton's pinned prebuilt LLVM
python scripts/pascal/strip_nvidia_components.py dist/triton-3.7.1-*.whl release/
```

A wheel you build yourself contains differently compiled binaries; vLLM for Pascal's identity check will not recognise
it (set `PASCAL_TRITON_ALLOW_UNVERIFIED=1` to run it anyway, at your own risk).
