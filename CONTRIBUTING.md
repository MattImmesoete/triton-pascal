# Contributing to Triton for Pascal GPUs

This repository is an unofficial fork of Triton v3.7.1 that adds what NVIDIA Pascal (compute capability 6.1) needs; see
[PASCAL.md](PASCAL.md).

## What is accepted

Pull requests are welcome for a narrow scope, **issue first**: bugs in the Pascal changes and reports or fixes for
other `sm_61` hardware. Open an issue and agree on the approach before writing a non-trivial change. Everything else
belongs in [upstream Triton](https://github.com/triton-lang/triton).

## Pull requests

- Open them against this repository's default branch, never upstream.
- Behaviour on compute capability 7.0 and newer must not change.
- Run `python -m pytest python/test/unit/cuda/test_pascal.py -v` (no GPU needed; the compile tests need a CUDA 12
  `ptxas`) and include the result. Say which GPUs you ran on, or that you ran on none.
- Sign off every commit (`git commit -s`, [Developer Certificate of Origin](https://developercertificate.org/)).
- If you used AI assistance, say so. You must understand and be able to defend every changed line.
