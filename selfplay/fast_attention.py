"""Self-attention over the 13 board tokens, written for this one small shape.

PyTorch's attention is built for long sequences. On 13 tokens its bookkeeping costs more than
the arithmetic: about 8 times as long as `fast_attention.metal` when learning on Metal, and about
twice as long as `fast_attention.c` on a CPU core. Results agree to rounding. Other machines, and
other token counts, use PyTorch's version.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

TOKENS = 13
_HERE = Path(__file__).parent


@functools.cache
def _metal():
    return torch.mps.compile_shader((_HERE / "fast_attention.metal").read_text())


@functools.cache
def _arm():
    """The compiled C routines, or None where they cannot be built."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    source = _HERE / "fast_attention.c"
    name = f"vgc_attention_{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.so"
    built = Path(tempfile.gettempdir()) / name
    if not built.exists():
        part = built.with_suffix(f".{os.getpid()}")
        flags = ["-O3", "-mcpu=native", "-ffp-contract=fast", "-shared", "-fPIC"]
        try:
            subprocess.run(["clang", *flags, "-o", part, source], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        part.replace(built)
    return ctypes.CDLL(str(built))


def _call(function, tensors, sizes):
    pointers = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    function(*pointers, *map(ctypes.c_long, sizes))


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, heads):
        boards, width = len(x) // TOKENS, x.shape[1] // 3
        out = x.new_empty(len(x), width)
        att = x.new_empty(boards, heads, TOKENS, TOKENS)
        if x.device.type == "mps":
            _metal().fwd(x, out, att, heads, width // heads, threads=(TOKENS, heads, boards))
        else:
            _call(_arm().att_forward, (x, out, att), (boards, heads, width // heads))
        ctx.save_for_backward(x, att)
        ctx.heads = heads
        return out

    @staticmethod
    def backward(ctx, grad):
        x, att = ctx.saved_tensors
        boards, heads = len(x) // TOKENS, ctx.heads
        size = x.shape[1] // 3 // heads
        grad, out = grad.contiguous(), torch.empty_like(x)
        if x.device.type == "mps":
            scores, threads = torch.empty_like(att), (TOKENS, heads, boards)
            _metal().bq(x, att, grad, out, scores, heads, size, threads=threads)
            _metal().bkv(x, att, grad, out, scores, heads, size, threads=threads)
        else:
            _call(_arm().att_backward, (x, att, grad, out), (boards, heads, size))
        return out, None


def attention(x: torch.Tensor, tokens: int, heads: int) -> torch.Tensor:
    """Attend within each board. `x` is (boards * tokens, 3 * width): queries, keys, values."""
    width = x.shape[1] // 3
    native = x.device.type == "mps" or (x.device.type == "cpu" and _arm() is not None)
    if native and tokens == TOKENS and width // heads % 16 == 0 and x.dtype == torch.float32:
        return _Attention.apply(x.contiguous(), heads)
    y = x.view(-1, tokens, 3, heads, width // heads).permute(2, 0, 3, 1, 4)
    return F.scaled_dot_product_attention(*y.unbind(0)).transpose(1, 2).reshape(-1, width)
