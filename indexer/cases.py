"""Fixed P1-P8 inputs and the independent CPU reference."""

import torch


CASES = (
    (1, 512, 256, 2), (1, 4096, 2048, 2), (4, 2048, 2048, 1),
    (1, 1, 2048, 1), (16, 1, 2048, 2), (1, 1, 32768, 2),
    (1, 1, 32768, 1), (1, 1, 32768, 1),
)


def make_inputs(case):
    batch, rows, keys, _ = CASES[case - 1]
    torch.manual_seed(441 + case)
    return (
        torch.randn(batch, rows, 32, 128).to(torch.float8_e4m3fn),
        torch.randn(batch, keys, 1, 128).to(torch.float8_e4m3fn),
        torch.rand(batch, rows, 32) + 0.5,
        torch.rand(batch, keys, 1) + 0.5,
        torch.randn(batch, rows, 32) / 64,
    )


def check_reference(query, key, query_scale, key_scale, weights, outputs, ratio):
    batch, rows = query.shape[:2]
    keys = key.shape[1]
    top = outputs[0].shape[-1]
    counts = [0] * len(outputs)
    positions = torch.arange(keys)[None, :]
    for n in range(batch):
        key_t = key[n, :, 0].float().T
        for start in range(0, rows, 16):
            end = min(start + 16, rows)
            heads = (query[n, start:end].float() @ key_t).relu()
            scale = query_scale[n, start:end] * weights[n, start:end]
            scores = (heads * scale[:, :, None]).sum(1) * key_scale[n, :, 0]
            lengths = (keys * ratio - rows + torch.arange(start, end) + 1) // ratio
            ranked = scores.bfloat16().masked_fill(positions >= lengths[:, None], -torch.inf)
            cutoff = ranked.topk(top).values[:, -1, None]

            for i, output in enumerate(outputs):
                idx = output[n, start:end]
                valid = idx >= 0
                count = valid.sum(1)
                safe = idx.clamp(0, keys - 1)
                mask = torch.zeros(end - start, keys + 1, dtype=torch.bool)
                mask.scatter_(1, torch.where(valid, safe, keys), True)
                selected = mask[:, :keys]
                bad = (
                    (idx < -1).any(1)
                    | (idx >= lengths[:, None]).any(1)
                    | (count != lengths.clamp_max(top))
                    | (selected.sum(1) != count)
                    | (valid & (ranked.gather(1, safe) < cutoff)).any(1)
                    | ((ranked > cutoff) & ~selected).any(1)
                )
                counts[i] += int(bad.sum())
    return counts
