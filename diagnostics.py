import torch
from torch.utils.data import default_collate


def neighbors(z):
    """归一化拼接 Z 上的全局余弦近邻。"""
    result = []
    z = torch.nn.functional.normalize(z, dim=1)
    for start in range(0, len(z), 512):
        sim = z[start:start + 512] @ z.T
        rows = torch.arange(len(sim))
        sim[rows, start + rows] = -torch.inf
        result.append(sim.topk(min(10, len(z) - 1), dim=1).indices)
    return torch.cat(result)


def retention(reference, z):
    current = neighbors(z)
    return (current[:, :, None] == reference[:, None, :]).any(dim=2).float().mean().item()


def probe(model, dataset, seed, device, mode, point, size, local, align):
    """同一组样本上测量两目标对各编码器的梯度，不写入 .grad。"""
    ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:size]
    xs, _, _ = default_collate([dataset[i] for i in ids.tolist()])
    xs = {v: x.to(device) for v, x in xs.items()}
    params = list(model.encoders.parameters())
    flags = [p.requires_grad for p in params]
    model.encoders.requires_grad_(True)
    try:
        a, b = [torch.autograd.grad(fn(xs), params) for fn in (local, align)]
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
    rows, start = [], 0
    for v, encoder in enumerate(model.encoders):
        end = start + len(list(encoder.parameters()))
        x, y = [torch.cat([p.flatten() for p in grads[start:end]]) for grads in (a, b)]
        nx, ny = x.norm().item(), y.norm().item()
        cosine = torch.dot(x, y).item() / (nx * ny) if min(nx, ny) > 1e-8 else None
        rows.append(dict(mode=mode, point=point, view=v+1, samples=size,
                         local_norm=nx, align_norm=ny, cosine=cosine))
        start = end
    return rows
