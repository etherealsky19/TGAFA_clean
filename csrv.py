"""跨阶段残差融合。默认复用 confirm 和 generalize，仅读取检查点。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from dataloader import MATKind
from metrics import evaluate, extract
from Network import Network


GROUPS = {"confirm": ["BDGP", "100leaves", "Scene15"],
          "generalize": ["COIL20", "Handwritten", "Caltech5V"]}
METHODS = ["B0", "M1", "M2", "M3", "M4"]


def residual(x, y, folds, ratio):
    """仅用训练折估计均值、映射和截距，在留出折计算预测误差。"""
    out = np.empty_like(y)
    for train, test in folds:
        mx, my = x[train].mean(0), y[train].mean(0)
        a, b = x[train] - mx, y[train] - my
        gram = a.T @ a
        reg = ratio * max(gram.diagonal().mean(), 1e-12)
        weight = np.linalg.solve(gram + reg * np.eye(x.shape[1]), a.T @ b)
        out[test] = y[test] - my - (x[test] - mx) @ weight
    return out - out.mean(0)


def graph(x, k):
    """分块计算全局余弦近邻，排除自身，再对称化。"""
    n = len(x)
    cols = []
    for start in range(0, n, 512):
        score = x[start:start + 512] @ x.T
        rows = np.arange(len(score))
        score[rows, rows + start] = -np.inf
        cols.append(np.argpartition(-score, k - 1, axis=1)[:, :k])
    g = csr_matrix((np.ones(n*k), (np.arange(n).repeat(k),
                    np.vstack(cols).ravel())), shape=(n, n))
    return (g + g.T) * 0.5


def smoothness(r, g):
    """M2 = max(0, 1 - 归一化拉普拉斯能量)。"""
    degree = np.asarray(g.sum(axis=1)).ravel()
    h = r - np.average(r, axis=0, weights=degree)
    den = degree @ np.sum(h*h, axis=1)
    return float(np.clip(np.sum(h * (g @ h)) / den, 0, 1)) if den > 1e-12 else 0.


def partial_score(x, r, g):
    """上三角与双向非对角等价。对非对角向量去均值，再控制来源视图另一阶段的相似度。
    对中心化矩阵 a,b，用 ||a.T @ b||_F^2 计算两个 Gram 矩阵内积，避免保存 N*N。
    """
    x = x - x.mean(0)
    r = r - r.mean(0)
    size = len(x) * (len(x) - 1)
    dx, dr = np.sum(x*x, axis=1), np.sum(r*r, axis=1)
    total = float(g.sum())

    def dot(a, b, da, db):
        return np.square(a.T @ b).sum() - da @ db - da.sum()*db.sum()/size

    def cross(a, da):
        return np.sum(a * (g @ a)) + da.sum()*total/size

    xx, rr = dot(x, x, dx, dx), dot(r, r, dr, dr)
    gg = g.multiply(g).sum() - total**2/size
    xr, xg, rg = dot(x, r, dx, dr), cross(x, dx), cross(r, dr)
    if xx > 1e-12:
        rg -= xr*xg/xx
        rr -= xr*xr/xx
        gg -= xg*xg/xx
    if min(rr, gg) <= 1e-12:
        return 0.
    return float(np.clip(rg / np.sqrt(rr*gg), -1, 1))


def blocks(z0, z1, views, seed, args):
    n = len(z0)
    if views < 2 or n <= args.k + 1 or n < args.folds:
        raise ValueError("要求视图数 >= 2、N > k+1、N >= folds")
    folds = list(KFold(args.folds, shuffle=True, random_state=seed).split(z0))
    perm = np.random.default_rng(seed).permutation(n)
    zs = [[normalize(x.astype(np.float64)) for x in np.split(z, views, axis=1)]
          for z in (z0, z1)]
    graphs = [graph(x, args.k) for x in zs[0]]
    total = sum(graphs)
    parts, records = [], []
    for v in range(views):
        ref = (total - graphs[v]) / (views - 1)
        shuffled = ref[perm][:, perm]
        for t in (0, 1):
            x, y = zs[1-t][v], zs[t][v]
            r = residual(x, y, folds, args.ratio)
            q = partial_score(x, r, ref)
            null = partial_score(x, r, shuffled)
            w = [1., smoothness(r, ref), max(q, 0.), max(null, 0.)]
            # 每个原视图块的平方范数约为 N/V。只压低过大残差，避免放大趋零的误差。
            rms = np.linalg.norm(r) / np.sqrt(n)
            part = (r / (max(1., rms)*np.sqrt(views))).astype(np.float32)
            parts.append(part)
            records.append(dict(view=v+1, target=f"R{t}", rms=rms, q=q, q_null=null,
                                **dict(zip(METHODS[1:], w))))
    return parts, records


def load_features(folder, data, seed, device):
    cfg = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    if (cfg["n"], cfg["dims"], cfg["seed"], cfg["classes"]) != (
            len(data), list(data.get_dims()), seed, data.num_classes):
        raise ValueError(f"{folder} 数据或种子不匹配")
    model = Network(data.num_views, data.get_dims(), cfg["feature_dim"],
                    cfg["high_feature_dim"]).to(device)
    zs = []
    for mode in ("freeze", "tune"):
        state = torch.load(folder / f"{mode}.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        zs.append(extract(model, device, data, cfg["eval_batch"] or len(data))["z"].numpy())
    return zs[0], zs[1], cfg["n_init"] or (20 if len(data) > 5000 else 50)


def run(folder, data, seed, device, args):
    z0, z1, count = load_features(folder, data, seed, device)
    base = np.concatenate([z0, z1], axis=1)
    parts, records = blocks(z0, z1, data.num_views, seed, args)
    scores = []
    for method in METHODS:
        extra = [] if method == "B0" else [
            part * np.float32(np.sqrt(args.beta * row[method]))
            for part, row in zip(parts, records) if args.beta * row[method] > 0]
        x = np.concatenate([base] + extra, axis=1) if extra else base
        model = KMeans(n_clusters=data.num_classes, n_init=count, random_state=seed).fit(x)
        nmi, ari, acc, pur = evaluate(data.Y.reshape(-1), model.labels_)
        energy = sum(float(np.sum(a*a)) for a in extra) / float(np.sum(base*base))
        scores.append(dict(method=method, acc=acc, nmi=nmi, ari=ari, pur=pur,
                           delta_acc=acc-scores[0]["acc"] if scores else 0.,
                           energy_ratio=energy, active_clusters=len(np.unique(model.labels_)),
                           n_init=count))
        print(folder.name, method, f"ACC={acc:.5f} energy={energy:.6f}", flush=True)
    return scores, records


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 181])
    parser.add_argument("--tag")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--output", default="results/csrv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=1.)
    args = parser.parse_args()
    if bool(args.tag) != bool(args.datasets):
        parser.error("--tag 和 --datasets 需同时指定")
    if args.folds < 2 or args.k < 1 or args.ratio <= 0 or args.beta < 0:
        parser.error("要求 folds >= 2, k >= 1, ratio > 0, beta >= 0")
    groups = {args.tag: args.datasets} if args.tag else GROUPS
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics, weights = [], []
    for tag, names in groups.items():
        for name in names:
            data = MATKind(name, args.data_dir)
            for seed in args.seeds:
                folder = Path("results") / tag / f"{name}_{seed}"
                for file in ("args.json", "freeze.pth", "tune.pth"):
                    if not (folder / file).is_file():
                        parser.error(f"缺少 {folder / file}，请在保存模型的机器运行")
                info = dict(tag=tag, dataset=name, seed=seed, k=args.k,
                            ratio=args.ratio, folds=args.folds, beta=args.beta)
                with threadpool_limits(limits=1):
                    scores, records = run(folder, data, seed, device, args)
                metrics.extend({**info, **row} for row in scores)
                weights.extend({**info, **row} for row in records)
                save(output / "metrics.csv", metrics)
                save(output / "weights.csv", weights)
    print(f"完成 {len(metrics)//5} 组，结果位于 {output}")
