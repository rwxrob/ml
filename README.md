# Machine Learning Projects

Experiments with building small LLMs on an AMD Radeon RX 9070 XT under WSL2.

## Setup

```bash
./setup
```

This installs the system packages with `sudo apt-get`, installs about 7 GB of
Python packages into `.venv`, and runs the GPU test. It is safe to run again.

## GPU test

```bash
.venv/bin/python gputest.py
```

The test ends in `PASS` or in a `FAIL` line with a suggested fix. It checks
WSL2 GPU passthrough, compares GPU math against the CPU, measures matrix
multiply speed, and trains a tiny GPT in fp32 and bf16.

## Notes

- ROCm builds of PyTorch use the `cuda` device name for AMD GPUs, so most
  PyTorch tutorials work unchanged. Not finding `nvidia-smi` is expected.
- AMD calls ROCm 10.2.0 on WSL2 a technology preview. Profiling and GPU
  debugging are not supported there.
- The profiler can flood output with `rocprofiler agent` errors. Set
  `ROCPROFILER_REGISTER_ENABLED=0` in your own scripts, before importing
  torch, as `gputest.py` does.
- About 16 GB of video memory is plenty to train models from scratch in the
  tens of millions of parameters, probably up to a few hundred million with
  bf16, and to fine-tune some small existing models. These are estimates.
- In the test's 10.9M parameter GPT, bf16 trained about 3.5x faster than
  fp32 (roughly 450,000 vs. 130,000 tokens/s).
- A passing test shows the GPU computes and learns correctly on one small
  batch. It says nothing about model quality or long-run stability.
- If torch sees no GPU, update AMD Software: Adrenalin Edition in Windows,
  then run `wsl --shutdown`.
- [AMD's install guide](https://rocm.docs.amd.com/en/latest/install/rocm.html)

## License

[Apache License 2.0](LICENSE)
