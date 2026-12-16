import os

os.environ["OMP_NUM_THREADS"] = "3"

import random
import argparse
import pprint
import numpy as np

import torch
import torch.nn as nn

from metrics import valid
from Network import Network,build_s_cat
from loss import ContrastiveLoss
from Logger import get_logger
from dataloader import MATKind
from topology_attention import AttentionMechanism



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


def resolve_batch_size(num_samples):
    """根据数据集大小确定批次大小。

    参数:
        num_samples: 数据集样本数量。

    返回:
        超过 10000 个样本时返回 ``2048``，超过 1000 个样本时返回
        ``256``，否则返回完整数据集大小。
    """
    if num_samples > 5000:
        return 1024
    # if num_samples > 1000 and num_classes<10:
    #     return 256
    return num_samples


def pretrain(epoch):
    """执行一轮重构预训练。

    参数:
        epoch: 当前轮次编号。
    """
    total_loss = 0.0
    mse = nn.MSELoss()
    for xs, _, _ in dataloader:
        xs = {v: xs[v].to(device) for v in range(num_views)}
        optimizer.zero_grad()
        #_, _, xrs, _ = model(xs)
        xrs = model.forward_pre(xs)
        r_loss = sum(mse(xrs[v], xs[v]) for v in range(num_views)) / num_views
        r_loss.backward()
        optimizer.step()
        total_loss += r_loss.item()
    print(f"PretrainEpoch({epoch}),Loss:{total_loss:.4f}")


def specificity_train(epoch):
    """执行一轮特定流形训练。

    参数:
        epoch: 当前轮次编号。
    """
    total_loss = 0.0
    mse = nn.MSELoss()
    for xs, _, _ in dataloader:
        xs = {v: xs[v].to(device) for v in range(num_views)}
        optimizer.zero_grad()
        zs, xrs = model.forward_spe(xs)
        k_spe = max(5, xs[0].size(0) // num_classes // 4)
        #k_spe = 2
        sp_loss = 0.0
        for v in range(num_views):
            sp_loss = sp_loss + mse(xs[v], xrs[v]) + con_loss.forward_spe(
                zs[v], xs[v], k_spe
            )
            #sp_loss = sp_loss + mse(xs[v], xrs[v]) +mse(AttentionMechanism(zs[v],xs[v]),zs[v])
        sp_loss = sp_loss / num_views
        sp_loss.backward()
        optimizer.step()
        total_loss += sp_loss.item()
    print(f"SpecificityEpoch({epoch}),Loss:{total_loss:.4f}")


def consistency_train(epoch, con_optimizer):
    """执行一轮一致阶段训练。

    参数:
        epoch: 当前轮次编号。
        con_optimizer: 一致投影和融合层的优化器。
    """
    total_loss = 0.0
    for xs, _, _ in dataloader:
        xs = {v: xs[v].to(device) for v in range(num_views)}
        con_optimizer.zero_grad()

        hs,cf,zs = model.forward_con(xs)
        k_con = max(5, xs[0].size(0) // num_classes)
        #k_con = 5
        #zs_all = build_s_cat(zs)
        #cf = AttentionMechanism(cf,zs)
        # for v in range(num_views):
        #     hs[v] = AttentionMechanism(hs[v],zs)
        loss_con = sum(
            con_loss(cf, hs[v], view_s=xs, k=k_con)
            #con_loss(cf, hs[v])
            for v in range(num_views)
        ) / num_views
        loss_con.backward()
        con_optimizer.step()
        total_loss += loss_con.item()
    print(f"ConsistencyEpoch({epoch}),Loss:{total_loss:.4f}")


def _pack(res):
    """将评价元组转换为保留三位小数的字典。

    参数:
        res: 元组 ``(NMI, ARI, ACC, PUR)``。

    返回:
        以指标名称为键的字典。
    """
    nmi, ari, acc, pur = res
    return {
        "nmi": round(nmi, 3),
        "ari": round(ari, 3),
        "acc": float(round(acc, 3)),
        "pur": float(round(pur, 3)),
    }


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
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)


    logger = get_logger(args.dataset, "logs")
    dataset = MATKind(args.dataset, "./data")
    num_views = dataset.num_views
    num_classes = dataset.num_classes
    nums = len(dataset)
    dims = dataset.get_dims()
    args.batch_size = resolve_batch_size(nums)

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=(args.batch_size < nums),
    )

    setup_seed(args.seed)
    model = Network(
        num_views, dims, args.feature_dim,
        args.high_feature_dim).to(device)
    print(model)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    con_loss = ContrastiveLoss(neighbor_metric=args.neighbor_metric)
    spe_metric, con_metric = {}, {}

    model.consistency_layers.requires_grad_(False)
    model.fusion_layer.requires_grad_(False)
    for epoch in range(args.pre_epochs):
        pretrain(epoch)

    for epoch in range(args.spe_epochs):
        specificity_train(epoch)
    model.eval()
    if args.spe_epochs > 0:
        spe_metric = _pack(valid(model, device, dataset, nums, 1, seed=args.seed))

    if args.con_epochs > 0:
        model.encoders.requires_grad_(False)
        model.decoders.requires_grad_(False)
        model.consistency_layers.requires_grad_(True)
        model.fusion_layer.requires_grad_(True)

        con_optimizer = torch.optim.Adam(
            list(model.consistency_layers.parameters()) + list(model.fusion_layer.parameters()),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        model.train()
        for epoch in range(args.con_epochs):
            consistency_train(epoch, con_optimizer)
        model.eval()
        con_metric = _pack(valid(model, device, dataset, nums, 2, seed=args.seed))

    info = {
        "备注": "无预训练 原始共同邻居hsss",
        "spe_metric(ss)": spe_metric,
        "con_metric(cf)": con_metric,
        "epoch_metric": {
            "pre_epochs": args.pre_epochs,
            "spe_epochs": args.spe_epochs,
            "con_epochs": args.con_epochs,
        },
        "feature_dim": {
            "feature_dim": args.feature_dim,
            "high_feature_dim": args.high_feature_dim,
        },
        "args": {
            "batchsize": args.batch_size,
            "neighbor_metric": args.neighbor_metric,
            "seed": args.seed,
        },
        "cuda": {
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu"
        },
    }
    logger.info(pprint.pformat(info, width=80, sort_dicts=False))
    os.makedirs("./models", exist_ok=True)
    torch.save(model.state_dict(), f"./models/{args.dataset}_{args.seed}.pth")
    print(f"已保存./models/{args.dataset}_{args.seed}.pth模型")
