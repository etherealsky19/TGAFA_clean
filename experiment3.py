"""实验三。复用 confirm 权重，检查全局类别结构与 KMeans 划分。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from Network import Network
from dataloader import MATKind
from metrics import cluster_acc, extract


def diagnose(feature, labels, seed, n_init):
    x = feature.numpy()
    _, y = np.unique(labels.reshape(-1), return_inverse=True)
    k = len(np.unique(y))
    # 聚类只使用预先给定的类数。真实标签仅用于事后诊断。
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(x)
    a = x.astype(np.float64)
    centers = np.stack([a[y == i].mean(axis=0) for i in range(k)])
    dist = euclidean_distances(a, centers, squared=True)
    rows = np.arange(len(y))
    own = dist[rows, y].copy()
    dist[rows, y] = np.inf
    other = dist.min(axis=1)
    total = np.square(a - a.mean(axis=0)).sum()
    within = own.sum()
    return dict(acc=cluster_acc(y, km.labels_),
                between_share=1 - within / total if total else None,
                nearest_own=float(np.mean(own < other)),
                km_over_true=km.inertia_ / within if within else None)


def analyze(folder, data, seed, device):
    cfg = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    if (cfg["n"], cfg["dims"], cfg["seed"], cfg["classes"]) != (
            len(data), list(data.get_dims()), seed, data.num_classes):
        raise ValueError(f"{folder} 数据或种子不匹配")
    with (folder / "metrics.csv").open(encoding="utf-8-sig") as f:
        ref = {(r["mode"], r["feature"]): float(r["acc"]) for r in csv.DictReader(f)}
    model = Network(data.num_views, data.get_dims(), cfg["feature_dim"],
                    cfg["high_feature_dim"]).to(device)
    count = cfg["n_init"] or (20 if len(data) > 5000 else 50)
    for mode in ("freeze", "tune"):
        model.load_state_dict(torch.load(folder / f"{mode}.pth", map_location="cpu", weights_only=True))
        feats = extract(model, device, data, cfg["eval_batch"] or len(data))
        for key in ("z", "h", "zh"):
            stats = diagnose(feats[key], data.Y, seed, count)
            diff = stats["acc"] - ref[mode, key]
            if abs(diff) > 0.001:
                print(f"注意 {folder} {mode} {key} ACC 与实验一相差 {diff:+.5f}")
            yield dict(mode=mode, feature=key, **stats, acc_minus_ex1=diff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["BDGP", "100leaves", "Scene15"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 181])
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--tag", default="confirm")
    args = parser.parse_args()
    root = Path("results") / args.tag
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []
    for name in args.datasets:
        data = MATKind(name, args.data_dir)
        for seed in args.seeds:
            print(name, seed, flush=True)
            with threadpool_limits(limits=1):
                for row in analyze(root / f"{name}_{seed}", data, seed, device):
                    records.append(dict(dataset=name, seed=seed, **row))
    output = root / "experiment3.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(output)
