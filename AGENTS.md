# Agent Instructions for Triton for Pascal GPUs

This is an **unofficial fork** of Triton v3.7.1 for NVIDIA Pascal GPUs (compute capability 6.1). Read
[PASCAL.md](PASCAL.md) for the changes and the build, and [CONTRIBUTING.md](CONTRIBUTING.md) for what is accepted.

- Never open issues or pull requests against `triton-lang/triton` from this work. Pass
  `--repo MattImmesoete/triton-pascal` to `gh`.
- Generated code for compute capability 7.0 and newer must stay unchanged: guard every Pascal change by capability.
- Use a CUDA 12 toolkit: CUDA 13 has no `sm_61`.
- Test: `python -m pytest python/test/unit/cuda/test_pascal.py -v`.
- Build from a branch whose name starts with `release`, and run `scripts/pascal/strip_nvidia_components.py` on the
  wheel before publishing it.
- Do not claim a result on Pascal that was not run on a Pascal GPU.
- Sign off every commit (`git commit -s`).
