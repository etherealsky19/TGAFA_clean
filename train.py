import os

os.environ["OMP_NUM_THREADS"] = "3"

import random
import argparse
import csv
import json
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
from metrics import extract, cluster
from diagnostics import neighbors, retention, probe
from Network import Network
from loss import ContrastiveLoss
from dataloader import MATKind



def setup_seed(seed):
    """设置训练过程中使用的全部随机种子。

    参数:
        seed: 随机种子。
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def local_loss(xs, pre=False):
    zs, xrs = model.forward_spe(xs)
    k = max(5, len(zs[0]) // num_classes // 4)
    total = 0.0
    for v, z in enumerate(zs):
        total = total + nn.functional.mse_loss(xrs[v], xs[v])
        if not pre:
            total = total + con_loss.forward_spe(z, xs[v], k)
    return total / num_views


def alignment_loss(xs):
    hs, cf, _ = model.forward_con(xs)
    k = max(5, len(cf) // num_classes)
    weights = con_loss.common_weights(xs, k)
    return sum(con_loss(cf, h, weights=weights) for h in hs) / num_views


def train_epochs(stage, epochs, optimizer):
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for xs, _, _ in dataloader:
            xs = {v: x.to(device) for v, x in xs.items()}
            optimizer.zero_grad(set_to_none=True)
            if stage in ("pre", "spe"):
                loss = local_loss(xs, stage == "pre")
            else:
                loss = alignment_loss(xs)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{stage} 第 {epoch + 1} 轮损失异常")
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"{stage} Epoch({epoch+1}/{epochs}), Loss:{total/len(dataloader):.5f}")


def record(mode, values, names, keep=None):
    for key in names:
        nmi, ari, acc, pur = cluster(values[key], dataset, args.seed, args.n_init)
        rows.append(dict(dataset=args.dataset, seed=args.seed, mode=mode, feature=key,
                         nmi=nmi, ari=ari, acc=acc, pur=pur, z_knn10=keep))
        print(f"{mode}/{key} ACC={acc:.4f} NMI={nmi:.4f} ARI={ari:.4f} PUR={pur:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train")
    parser.add_argument("--dataset", default="Dermatology", help="数据集名称")
    parser.add_argument("--learning_rate", default=0.0003, type=float, help="学习率")
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--pre_epochs", default=100, type=int, help="预训练轮次")
    parser.add_argument("--spe_epochs", default=200, type=int, help="特定阶段轮次")
    parser.add_argument("--con_epochs", default=200, type=int, help="一致阶段轮次")
    parser.add_argument("--feature_dim", default=128, type=int, help="低级特征维度")
    parser.add_argument("--high_feature_dim", default=128, type=int, help="一致特征维度")
    parser.add_argument(
        "--neighbor_metric",
        default="euclidean",
        choices=("euclidean", "cosine"),
        help="构造近邻图时使用的距离度量",
    )
    parser.add_argument("--seed", default=10, type=int, help="种子")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--output", default="results")
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--mode", choices=("freeze", "tune"), default="freeze")
    parser.add_argument("--compare", action="store_true", help="同一起点比较冻结和解冻")
    parser.add_argument("--probe", action="store_true", help="额外测量编码器梯度")
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--eval_batch", type=int, default=0)
    parser.add_argument("--n_init", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch_size, args.eval_batch, args.n_init, args.pre_epochs, args.spe_epochs, args.con_epochs) < 0:
        parser.error("批大小、初始化次数和轮次不能为负")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MATKind(args.dataset, args.data_dir)
    num_views = dataset.num_views
    num_classes = dataset.num_classes
    nums = len(dataset)
    batch = min(nums, args.batch_size or (1024 if nums > 5000 else nums))
    if min(num_views, num_classes, batch) < 2:
        parser.error("需要至少两个视图、两个类别和两个批内样本")
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch, shuffle=True, drop_last=batch < nums
    )
    folder = Path(args.output) / args.tag / f"{args.dataset}_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args), actual_batch=batch, n=nums, classes=num_classes,
                    dims=dataset.get_dims(), device=str(device))
    (folder / "args.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    setup_seed(args.seed)
    model = Network(num_views, dataset.get_dims(), args.feature_dim, args.high_feature_dim).to(device)
    con_loss = ContrastiveLoss(args.neighbor_metric)
    options = dict(lr=args.learning_rate, weight_decay=args.weight_decay)
    optimizer = torch.optim.Adam(model.parameters(), **options)
    model.consistency_layers.requires_grad_(False)
    model.fusion_layer.requires_grad_(False)
    train_epochs("pre", args.pre_epochs, optimizer)
    train_epochs("spe", args.spe_epochs, optimizer)
    del optimizer

    rows, probes = [], []
    before = extract(model, device, dataset, args.eval_batch or nums)
    record("spe", before, ["z"])
    reference = neighbors(before["z"]) if args.compare else None
    del before
    initial = deepcopy(model.state_dict()) if args.compare else None
    rng = torch.get_rng_state()
    model.consistency_layers.requires_grad_(True)
    model.fusion_layer.requires_grad_(True)
    model.decoders.requires_grad_(False)
    for mode in (["freeze", "tune"] if args.compare else [args.mode]):
        if initial is not None:
            model.load_state_dict(initial)
            torch.set_rng_state(rng)
        model.encoders.requires_grad_(mode == "tune")
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], **options)
        if args.probe:
            probes.extend(probe(model, dataset, args.seed, device, mode, "start",
                                min(batch, 512), local_loss, alignment_loss))
        train_epochs(mode, args.con_epochs, optimizer)
        if args.probe:
            probes.extend(probe(model, dataset, args.seed, device, mode, "end",
                                min(batch, 512), local_loss, alignment_loss))
        values = extract(model, device, dataset, args.eval_batch or nums)
        keep = retention(reference, values["z"]) if args.compare else None
        record(mode, values, ["z", "zh", "h", "cf"], keep)
        torch.save(model.state_dict(), folder / f"{mode}.pth")
        del optimizer, values

    for name, records in [("metrics", rows), ("gradients", probes)]:
        if records:
            with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
    print(folder)
