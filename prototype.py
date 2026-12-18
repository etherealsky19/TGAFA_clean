"""用第一阶段的聚类初始化对齐后的中心，比较无约束与置信度约束。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from dataloader import MATKind
from metrics import evaluate, extract
from Network import Network


def distances(x, centers):
    return euclidean_distances(x, centers, squared=True)


def margin(d):
    top = np.partition(d, 1, axis=1)[:, :2]
    return np.maximum(top[:, 1] - top[:, 0], 0)


def refine(x, initial, reference, penalty):
    """最小化平方误差与样本换簇代价之和。空簇保留上一轮中心。"""
    centers = initial.copy()
    index = np.arange(len(x))
    previous = reference.copy()
    for step in range(1, 101):
        cost = distances(x, centers)
        cost[index, reference] -= penalty
        labels = cost.argmin(axis=1)
        if np.array_equal(labels, previous):
            return labels, step
        previous = labels
        counts = np.bincount(labels, minlength=len(centers))
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, x)
        used = counts > 0
        centers[used] = sums[used] / counts[used, None]
    return previous, step


def predict(z0, z1, k, seed, n_init):
    if not 2 <= k < len(z0):
        raise ValueError("需要 2 <= K < N")
    def fit(x):
        return KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(x)

    first = fit(z0)
    ref = first.labels_
    if len(np.unique(ref)) != k:
        raise ValueError("第一阶段有效簇数不足")
    yield "stage1", ref, None, None
    yield "tune", fit(z1).labels_, None, None
    yield "concat", fit(np.concatenate([z0, z1], axis=1)).labels_, None, None

    # 仅传递样本归属，在新空间重算中心，不假设两个空间坐标一致。
    x = z1.astype(np.float64)
    initial = np.stack([x[ref == j].mean(axis=0) for j in range(k)])
    gap = margin(distances(z0.astype(np.float64), first.cluster_centers_.astype(np.float64)))
    # 用对齐后初始中心的平均间隔统一量纲。两个方案共用同一初始中心。
    scale = margin(distances(x, initial)).mean()
    penalty = scale * gap / max(gap.mean(), 1e-12)
    for name, weight in (("warm", 0.), ("protected", 1.)):
        pred, steps = refine(x, initial, ref, weight * penalty)
        yield name, pred, float(np.mean(pred != ref)), steps


def run(folder, dataset, seed, device):
    cfg = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    if (cfg["n"], cfg["dims"], cfg["seed"], cfg["classes"]) != (
            len(dataset), list(dataset.get_dims()), seed, dataset.num_classes):
        raise ValueError(f"{folder} 数据或种子不匹配")
    model = Network(dataset.num_views, dataset.get_dims(), cfg["feature_dim"],
                    cfg["high_feature_dim"]).to(device)
    features = []
    for mode in ("freeze", "tune"):
        state = torch.load(folder / f"{mode}.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        features.append(extract(model, device, dataset, cfg["eval_batch"] or len(dataset))["z"].numpy())
    count = cfg["n_init"] or (20 if len(dataset) > 5000 else 50)
    results = list(predict(*features, dataset.num_classes, seed, count))
    for name, pred, moved, steps in results:
        nmi, ari, acc, pur = evaluate(dataset.Y.reshape(-1), pred)
        yield dict(method=name, acc=acc, nmi=nmi, ari=ari, pur=pur, moved=moved,
                   steps=steps, active_clusters=len(np.unique(pred)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["BDGP", "100leaves", "Scene15"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 181])
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--tag", default="confirm")
    args = parser.parse_args()
    root = Path("results") / args.tag
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in args.datasets:
        data = MATKind(name, args.data_dir)
        for seed in args.seeds:
            with threadpool_limits(limits=1):
                for row in run(root / f"{name}_{seed}", data, seed, device):
                    rows.append(dict(dataset=name, seed=seed, **row))
                    print(name, seed, row["method"], f"ACC={row['acc']:.4f}", flush=True)
    output = root / "prototype.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)
