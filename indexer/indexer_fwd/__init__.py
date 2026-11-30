"""Dense FP8 Lightning Indexer public entry points."""

from functools import lru_cache, partial

import tilelang
import torch

from .decode import decode_score, decode_select
from .prefill import prefill_kernel

__all__ = ["prefill_fwd", "decode_fwd"]


def _inputs(query, key, query_scale, key_scale, weights, ratio):
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("query and key must be rank-4 BSND tensors")
    batch, rows = query.shape[:2]
    keys = key.shape[1]
    if min(batch, rows, keys) < 1 or type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("Shape dimensions must be positive and ratio must be 1 or 2")

    arguments = (
        ("query", query, (batch, rows, 32, 128), torch.float8_e4m3fn),
        ("key", key, (batch, keys, 1, 128), torch.float8_e4m3fn),
        ("query_scale", query_scale, (batch, rows, 32), torch.float32),
        ("key_scale", key_scale, (batch, keys, 1), torch.float32),
        ("weights", weights, (batch, rows, 32), torch.float32),
    )
    for name, tensor, shape, dtype in arguments:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with shape {shape} and dtype {dtype}")
        if tensor.device.type != "npu" or tensor.device != query.device:
            raise ValueError("All inputs must be on the same Ascend NPU")
    flattened = (
        query.view(-1, 128), key.view(-1, 128), query_scale.view(-1, 32),
        key_scale.view(-1), weights.view(-1, 32),
    )
    return batch, rows, keys, flattened


class _Forward:
    def __init__(self, output, kernels):
        self.output = output
        self.kernels = kernels

    def __call__(self):
        for kernel in self.kernels:
            kernel()
        return self.output


@lru_cache(maxsize=32)
def _compile_prefill(batch, rows, keys, ratio, top, launch_blocks, device):
    with torch.npu.device(device):
        return tilelang.compile(prefill_kernel(batch, rows, keys, ratio, top, launch_blocks), target="ascend")


@lru_cache(maxsize=32)
def _compile_decode(batch, keys, tile, top, device):
    with torch.npu.device(device):
        return (
            tilelang.compile(decode_score(batch, keys, tile), target="ascend"),
            tilelang.compile(decode_select(batch, keys, top), target="ascend"),
        )


def _bind_prefill(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    batch, rows, keys, flattened = _inputs(query, key, query_scale, key_scale, weights, ratio)
    if rows != keys * ratio or keys % 256 or not 256 <= keys <= 2048:
        raise ValueError("Prefill requires S = C * ratio with C in [256, 2048] aligned to 256")
    if cube_cores is None:
        # Torch NPU reports AIV counts on the 950, with two AIVs per AIC.
        cube_cores = torch.npu.get_device_properties(query.device).multi_processor_count // 2
    if type(cube_cores) is not int or cube_cores < 1:
        raise ValueError("cube_cores must be a positive integer")
    top = min(keys, 512)
    launch_blocks = min(cube_cores, batch * (rows // 8))
    kernel = _compile_prefill(batch, rows, keys, ratio, top, launch_blocks, query.device)

    output = torch.empty((batch, rows, 1, top), dtype=torch.int32, device=query.device)
    return _Forward(output, (partial(kernel, *flattened, output.view(-1, top)),))


def _bind_decode(query, key, query_scale, key_scale, weights, *, ratio):
    batch, rows, keys, flattened = _inputs(query, key, query_scale, key_scale, weights, ratio)
    if rows != 1 or keys % 512 or not 512 <= keys <= 32768:
        raise ValueError("Decode requires S = 1 with C in [512, 32768] aligned to 512")
    tile = 1024 if keys > 2048 and keys % 1024 == 0 else 512
    top = 512
    score, select = _compile_decode(batch, keys, tile, top, query.device)

    packed = torch.empty((batch, keys), dtype=torch.uint16, device=query.device)
    output = torch.empty((batch, 1, 1, top), dtype=torch.int32, device=query.device)
    return _Forward(output, (
        partial(score, *flattened, packed),
        partial(select, packed, output.view(batch, top)),
    ))


def prefill_fwd(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=None):
    """Return compressed-key indices for a dense causal prefill."""
    return _bind_prefill(query, key, query_scale, key_scale, weights, ratio=ratio, cube_cores=cube_cores)()


def decode_fwd(query, key, query_scale, key_scale, weights, *, ratio):
    """Return compressed-key indices for a single query per batch item."""
    return _bind_decode(query, key, query_scale, key_scale, weights, ratio=ratio)()
