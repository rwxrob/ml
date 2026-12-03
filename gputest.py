#!/usr/bin/env python3
"""Can this WSL2 system train small LLMs on its GPU?"""

import os
import sys
import time

# ROCm's profiler floods WSL2 with harmless "rocprofiler agent" errors
# (profiling is unsupported there), so keep it from attaching.
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")


def fail(msg, hint):
    print(f"FAIL  {msg}\n      -> {hint}")
    sys.exit(1)


def ok(msg):
    print(f"ok    {msg}", flush=True)


if not os.path.exists("/dev/dxg"):
    fail("/dev/dxg is missing", "WSL2 has no GPU passthrough; run 'wsl --update' in Windows")
ok("/dev/dxg exists (WSL2 GPU passthrough)")

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as e:
    hint = "run ./setup.sh, then use .venv/bin/python gputest.py"
    if ".so" in str(e):
        hint = "sudo apt install libatomic1 libgomp1 libquadmath0"
    fail(f"cannot import torch: {e}", hint)
ok(f"torch {torch.__version__}")

# ROCm builds of PyTorch expose AMD GPUs through the torch.cuda API.
if not torch.cuda.is_available():
    fail("torch sees no GPU", "update the AMD Windows driver, run 'wsl --shutdown', see README.md")
gpu = torch.device("cuda")
props = torch.cuda.get_device_properties(gpu)
free, total = torch.cuda.mem_get_info()
ok(f"GPU: {props.name}, {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free")

torch.manual_seed(0)
a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
error = ((a.to(gpu) @ b.to(gpu)).cpu() - a @ b).abs().max().item()
if not error < 1e-2:
    fail(f"GPU matrix multiply disagrees with CPU (max error {error})", "driver/ROCm mismatch")
ok(f"GPU math matches CPU (max error {error:.1e})")


def matmul_tflops(device, n, reps):
    x, y = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    x @ y  # warm up
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        z = x @ y
    z.sum().item()  # forces completion
    return 2 * n**3 * reps / (time.perf_counter() - start) / 1e12


cpu_speed = matmul_tflops(torch.device("cpu"), 2048, 5)
gpu_speed = matmul_tflops(gpu, 4096, 20)
ok(f"matmul: CPU {cpu_speed:.2f} TFLOPS, GPU {gpu_speed:.2f} TFLOPS ({gpu_speed / cpu_speed:.0f}x)")


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            p.view(b, t, self.heads, -1).transpose(1, 2)
            for p in self.qkv(self.norm1(x)).chunk(3, dim=-1)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab=256, dim=384, heads=6, layers=6, block=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(block, dim)
        self.blocks = nn.Sequential(*(Block(dim, heads) for _ in range(layers)))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.norm(self.blocks(x)))


# Train a real (tiny, byte-level) GPT to memorize one batch of this file.
with open(__file__, "rb") as f:
    data = torch.tensor(list(f.read()), dtype=torch.long)
starts = torch.randint(len(data) - 257, (32,))
batch = torch.stack([data[i : i + 257] for i in starts]).to(gpu)
inputs, targets = batch[:, :-1], batch[:, 1:]

for name, amp in (("fp32", False), ("bf16", True)):
    model = TinyGPT().to(gpu)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    steps, losses = 60, []
    for step in range(steps + 1):
        if step == 1:  # don't time the first, kernel-compiling step
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - start
    if not losses[-1] < losses[0] / 2:
        fail(f"{name} training did not learn (loss {losses[0]:.2f} -> {losses[-1]:.2f})", "GPU gradients are suspect")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    ok(
        f"{name} training, {params:.1f}M params: loss {losses[0]:.2f} -> {losses[-1]:.2f}, "
        f"{steps * inputs.numel() / elapsed:,.0f} tokens/s, "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    )

print("\nPASS  This system can train small LLMs on the GPU.")
