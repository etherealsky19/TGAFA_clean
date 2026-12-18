"""固定拼接特征，比较第一阶段初始化与单次、多次 KMeans++ 初始化。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from dataloader import MATKind
from metrics import evaluate, extract
from Network import Network


def predict(z0, z1, k, seed, n_init):
    x = np.concatenate([z0, z1], axis=1)
    first = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(z0)
    ref = first.labels_
    if len(np.unique(ref)) != k:
        raise ValueError("第一阶段有效簇数不足")
    centers = np.stack([x[ref == j].mean(axis=0) for j in range(k)])
    for name, init, count in (("concat", "k-means++", n_init),
                              ("concat_once", "k-means++", 1),
                              ("warm_concat", centers, 1)):
        model = KMeans(n_clusters=k, init=init, n_init=count, random_state=seed).fit(x)
        yield name, model.labels_, model.inertia_, model.n_iter_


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
    for name, pred, inertia, steps in results:
        nmi, ari, acc, pur = evaluate(dataset.Y.reshape(-1), pred)
        yield dict(method=name, acc=acc, nmi=nmi, ari=ari, pur=pur, inertia=inertia,
                   steps=steps, active_clusters=len(np.unique(pred)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 181])
    parser.add_argument("--tag")
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    if bool(args.tag) != bool(args.datasets):
        parser.error("--tag 和 --datasets 需同时指定")
    groups = {args.tag: args.datasets} if args.tag else {
        "confirm": ["BDGP", "100leaves", "Scene15"],
        "generalize": ["COIL20", "Handwritten", "Caltech5V"],
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for tag, names in groups.items():
        root = Path("results") / tag
        for name in names:
            data = MATKind(name, args.data_dir)
            for seed in args.seeds:
                with threadpool_limits(limits=1):
                    for row in run(root / f"{name}_{seed}", data, seed, device):
                        rows.append(dict(tag=tag, dataset=name, seed=seed, **row))
                        print(name, seed, row["method"], f"ACC={row['acc']:.4f}", flush=True)
    output = Path("results") / ("warm_concat.csv" if not args.tag else f"warm_concat_{args.tag}.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)

