"""只重跑全批第二阶段。固定正例，比较共享投票和排除查询视图的投票。"""
import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from dataloader import MATKind
from loss import ContrastiveLoss
from metrics import extract, cluster
from Network import Network
from train import setup_seed


@torch.no_grad()
def evidence(xs, loss, k):
    """沿用原始交集正例。每个视图只在双向近邻时提供一票。"""
    n = len(xs[0])
    if len(xs) < 2 or not 1 < k < n:
        raise ValueError("需要至少两个视图，且 1 < k < N")
    votes = []
    for v in range(len(xs)):
        dist = loss._neighbor_distance(xs[v])
        dist.fill_diagonal_(torch.inf)
        idx = dist.topk(k - 1, dim=1, largest=False).indices
        mask = torch.zeros_like(dist, dtype=torch.bool).scatter_(1, idx, True)
        votes.append(mask & mask.T)
    target = loss.common_weights(xs, k)
    return target, votes


@torch.no_grad()
def factors(mode, votes, negative):
    if mode == "B0":
        return [None] * len(votes)
    total = sum(v.float() for v in votes)
    if mode == "all":
        weight = (1 - 0.5 * total / len(votes)).masked_fill(~negative, 1.)
        return [weight] * len(votes)
    if mode != "other":
        raise ValueError(mode)
    return [(1 - 0.5 * (total - v.float()) / (len(votes)-1)).masked_fill(~negative, 1.)
            for v in votes]


def adjust(logits, negative, weight):
    """停止梯度的逐行校准。正例 logits 不动，负例指数和保持不变。"""
    if weight is None:
        return logits
    with torch.no_grad():
        mass = logits.exp().masked_fill_(~negative, 0.)
        scale = mass.sum(1, keepdim=True) / (mass * weight).sum(1, keepdim=True).clamp_min(1e-20)
        bias = (weight * scale).masked_fill_(~negative, 1.).log_()
    return logits + bias


def objective(model, xs, temperature, target, negative, weights):
    hs, cf, _ = model.forward_con(xs)
    keys = F.normalize(cf, dim=1).T
    total = 0.
    for h, w in zip(hs, weights):
        logits = (F.normalize(h, dim=1) @ keys) / temperature
        corrected = adjust(logits, negative, w)
        total = total - (target * corrected.log_softmax(dim=1)).sum(1).mean()
    return total / len(hs)


@torch.no_grad()
def audit(model, xs, temperature, negative, weights, labels):
    """仅在训练结束后用标签统计。固定当前 logits，比较校准前后负例中的同类质量占比。"""
    hs, cf, _ = model.forward_con(xs)
    y = torch.as_tensor(labels, device=cf.device).flatten()
    same = (y[:, None] == y[None, :]) & negative
    totals = [0., 0.]
    mass, error = 0., 0.
    for h, w in zip(hs, weights):
        logits = (F.normalize(h, dim=1) @ F.normalize(cf, dim=1).T) / temperature
        base = logits.softmax(1)
        new = adjust(logits, negative, w).softmax(1)
        a, b = (base * negative).sum(1), (new * negative).sum(1)
        error = max(error, (a-b).abs().max().item())
        mass += a.sum().item()
        for i, p in enumerate((base, new)):
            totals[i] += (p * same).sum().item()
    return dict(fn_raw=totals[0]/mass, fn_adjusted=totals[1]/mass,
                fn_delta=(totals[1]-totals[0])/mass, max_mass_error=error)


def run(data, folder, seed, device):
    cfg = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    n, views, classes = len(data), data.num_views, data.num_classes
    if (cfg["n"], cfg["seed"], cfg["classes"], cfg["dims"]) != (n, seed, classes, list(data.get_dims())):
        raise ValueError(f"{folder} 与当前数据、种子不匹配")
    if cfg["actual_batch"] != n or not cfg["compare"] or cfg["con_epochs"] < 1:
        raise ValueError("首版需要原全批 --compare 实验及非零对齐轮数")
    state = torch.load(folder / "freeze.pth", map_location="cpu", weights_only=True)
    enc = {k[len("encoders."):]: x for k, x in state.items() if k.startswith("encoders.")}
    del state
    xs = {v: torch.as_tensor(data.X[v], dtype=torch.float32, device=device) for v in range(views)}
    criterion = ContrastiveLoss(cfg["neighbor_metric"])
    k = max(5, n // classes)
    target, votes = evidence(xs, criterion, k)
    negative = target == 0
    rows = []
    for mode in ("B0", "all", "other"):
        # freeze 中的投影头已经训练过，只恢复编码器。三个分支从相同随机头开始。
        setup_seed(seed)
        model = Network(views, data.get_dims(), cfg["feature_dim"], cfg["high_feature_dim"])
        model.encoders.load_state_dict(enc)
        model.decoders.requires_grad_(False)
        model.to(device)
        if not rows:
            z0 = extract(model, device, data, cfg["eval_batch"] or n)["z"]
        weights = factors(mode, votes, negative)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                               lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        model.train()
        for _ in range(cfg["con_epochs"]):
            opt.zero_grad(set_to_none=True)
            loss = objective(model, xs, criterion.temperature, target, negative, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{folder} {mode}")
            loss.backward()
            opt.step()
        model.eval()
        stats = audit(model, xs, criterion.temperature, negative, weights, data.Y)
        if stats["max_mass_error"] > 1e-5:
            raise ArithmeticError("负例概率总量校验失败")
        z1 = extract(model, device, data, cfg["eval_batch"] or n)["z"]
        nmi, ari, acc, pur = cluster(torch.cat([z0, z1], 1), data, seed, cfg["n_init"])
        rows.append(dict(method=mode, acc=acc, nmi=nmi, ari=ari, pur=pur,
                         delta_acc=acc-rows[0]["acc"] if rows else 0.,
                         k=k, epochs=cfg["con_epochs"], **stats))
        print(folder.name, mode, f"ACC={acc:.5f} fn_delta={stats['fn_delta']:+.6f}", flush=True)
        del model, opt, weights, loss
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 181])
    parser.add_argument("--tag")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--output", default="results/relation/metrics.csv")
    args = parser.parse_args()
    if bool(args.tag) != bool(args.datasets):
        parser.error("--tag 和 --datasets 需同时指定")
    groups = {args.tag: args.datasets} if args.tag else {"confirm": ["BDGP"], "generalize": ["COIL20"]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for tag, names in groups.items():
        for name in names:
            data = MATKind(name, args.data_dir)
            for seed in args.seeds:
                folder = Path("results") / tag / f"{name}_{seed}"
                for file in ("args.json", "freeze.pth"):
                    if not (folder / file).is_file():
                        parser.error(f"需要训练机器上的 {folder / file}")
                with threadpool_limits(limits=2):
                    results = run(data, folder, seed, device)
                rows.extend(dict(tag=tag, dataset=name, seed=seed, **r) for r in results)
                tmp = output.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                tmp.replace(output)
    print(output)
