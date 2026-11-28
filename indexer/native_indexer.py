"""TileLang dispatch for the dense FP8 P1–P8 fixture."""

from functools import partial

import tilelang
import torch

from native_decode_packed import decode_pick as packed_pick, decode_score as packed_score
from native_decode_vector import decode_score as vector_score
from native_fused import prefill_score as fused_prefill
from native_fused_tuned import prefill_score as narrow_prefill
from native_key_pick import native_pick
from native_key_score import decode_score as sharded_decode
from native_prefill_pipeline import prefill_score as pipelined_prefill
from native_single_decode import prefill_score as fused_decode


class BoundIndexer:
    def __init__(self, score, select, output):
        self.score = score
        self.select = select
        self.output = output

    def __call__(self):
        self.score()
        if self.select is not None:
            self.select()
        return self.output


class DenseNativeIndexer:
    def __init__(self, batch, rows, keys, ratio, variant="parent"):
        self.batch, self.rows, self.keys = batch, rows, keys
        self.top = top = min(keys, 512)
        self.pick = None
        self.workspace_types = ()
        shape = (batch, rows, keys, ratio)
        pipeline_output = variant in ("prefill-pipe-store", "prefill-pipe-both")
        pipeline_mad = variant in ("prefill-pipe-mad", "prefill-pipe-both")
        core_loop = variant == "prefill-core-loop36" or pipeline_output or pipeline_mad
        if core_loop and shape != (1, 4096, 2048, 2):
            raise ValueError("prefill-core-loop36 requires the P2 fixture")
        if (core_loop or variant in (
            "prefill-pipeline", "prefill-packed", "prefill-bounded", "prefill-vector", "prefill-wide",
            "prefill-simd-select", "prefill-fma", "prefill-fma-retile", "prefill-core-loop36",
        )) and shape in (
            (1, 4096, 2048, 2), (4, 2048, 2048, 1)
        ):
            retiled = core_loop or variant == "prefill-fma-retile"
            paired_fma = retiled or variant == "prefill-fma"
            simd_select = variant == "prefill-simd-select" or paired_fma
            wide = variant == "prefill-wide" or (simd_select and batch == 1)
            group = 4 if batch == 1 or wide else 8
            tile = 256 if wide else 128
            if retiled:
                group, tile = (8 if batch == 1 else 4), 128
            packed = variant != "prefill-pipeline"
            self.strategy = f"{variant}-g{group}" if packed else f"pipelined-prefill-g{group}"
            score = pipelined_prefill(
                *shape, top, group=group, tile=tile, pack_scores=packed,
                bound_topk=simd_select or variant in ("prefill-bounded", "prefill-vector", "prefill-wide"),
                vector_columns=simd_select or variant in ("prefill-vector", "prefill-wide"),
                simd_select=simd_select,
                paired_fma=paired_fma,
                core_count=36 if core_loop else None,
                pipeline_output=pipeline_output,
                pipeline_mad=pipeline_mad,
            )
        elif shape in ((1, 512, 256, 2), (4, 2048, 2048, 1)):
            self.strategy = "fused-prefill-g8"
            score = fused_prefill(*shape, top)
        elif shape == (1, 4096, 2048, 2):
            self.strategy = "fused-prefill-g4"
            score = narrow_prefill(*shape, top)
        elif shape in ((1, 1, 2048, 1), (16, 1, 2048, 2)):
            self.strategy = "fused-short-decode"
            score = fused_decode(*shape, top)
        elif shape in ((1, 1, 32768, 1), (1, 1, 32768, 2)):
            if variant in (
                "packed-decode", "decode-vector", "decode-compact16", "decode-wide", "decode-simd-select",
            ):
                self.strategy = "packed-key-decode" if variant == "packed-decode" else variant
                self.workspace_types = (torch.uint16,)
                score = (
                    packed_score(batch, keys)
                    if variant == "packed-decode"
                    else vector_score(batch, keys, tile=1024 if variant in ("decode-wide", "decode-simd-select") else 512)
                )
                pick = packed_pick(
                    batch, keys, top, compact16=variant in ("decode-compact16", "decode-wide"),
                    simd_select=variant == "decode-simd-select",
                )
            else:
                self.strategy = "sharded-decode"
                self.workspace_types = (torch.uint8, torch.uint8, torch.uint32)
                score = sharded_decode(batch, keys, tile=256)
                pick = native_pick(*shape, top)
            self.pick = tilelang.compile(pick, target="ascend")
        else:
            raise ValueError(f"Unsupported P1–P8 shape {shape}")
        self.score = tilelang.compile(score, target="ascend")

    def bind(self, query, key, query_scale, key_scale, weights):
        batch, rows, keys = self.batch, self.rows, self.keys
        inputs = (query, key, query_scale, key_scale, weights)
        shapes = (
            (batch, rows, 32, 128), (batch, keys, 1, 128),
            (batch, rows, 32), (batch, keys, 1), (batch, rows, 32),
        )
        dtypes = (torch.float8_e4m3fn,) * 2 + (torch.float32,) * 3
        for name, tensor, shape, dtype in zip(
            ("query", "key", "query_scale", "key_scale", "weights"), inputs, shapes, dtypes
        ):
            if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous with shape {shape} and dtype {dtype}")
            if tensor.device.type != "npu" or tensor.device != query.device:
                raise ValueError("All inputs must be on the same Ascend NPU")

        flat = (
            query.view(-1, 128), key.view(-1, 128), query_scale.view(-1, 32),
            key_scale.view(-1), weights.view(-1, 32),
        )
        output = torch.empty((batch, rows, 1, self.top), device=query.device, dtype=torch.int32)
        out_flat = output.view(batch * rows, self.top)
        if self.pick is None:
            return BoundIndexer(partial(self.score, *flat, out_flat), None, output)

        workspace = tuple(
            torch.empty((batch * rows, keys), device=query.device, dtype=dtype)
            for dtype in self.workspace_types
        )
        return BoundIndexer(
            partial(self.score, *flat, *workspace),
            partial(self.pick, *workspace, out_flat),
            output,
        )
