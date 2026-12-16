import os

os.environ["OMP_NUM_THREADS"] = "3"

import random
import argparse
import pprint
import numpy as np

import torch
import torch.nn as nn

from metrics import valid
from Network import Network
from loss import ContrastiveLoss
from Logger import get_logger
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
    parser.add_argument("--dataset", default="BRCA", help="数据集名称")
    parser.add_argument("--learning_rate", default=0.0003, type=float, help="学习率")
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--pre_epochs", default=100, type=int, help="预训练轮次")
    parser.add_argument("--spe_epochs", default=200, type=int, help="特定阶段轮次")
    parser.add_argument("--con_epochs", default=200, type=int, help="一致阶段轮次")
    parser.add_argument("--feature_dim", default=128, type=int, help="低级特征维度")
    parser.add_argument("--high_feature_dim", default=128, type=int, help="一致特征维度")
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

    setup_seed(args.seed)
    model = Network(
        num_views, dims, args.feature_dim,
        args.high_feature_dim).to(device)
    checkpoint =torch.load(f"./models/{args.dataset}_{args.seed}.pth")
    model.load_state_dict(checkpoint)
    print(f"已加载./models/{args.dataset}_{args.seed}.pth模型")
    spe_metric = _pack(valid(model, device, dataset, args.batch_size, 1, seed=args.seed))
    con_metric = _pack(valid(model, device, dataset, args.batch_size, 2, seed=args.seed))

    info = {
        "备注": "无预训练 原始共同邻居 cf ",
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
        "args": {"batchsize": args.batch_size, "seed": args.seed},
        "cuda": {
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "cpu"
        },
    }
    logger.info(pprint.pformat(info, width=80, sort_dicts=False))
