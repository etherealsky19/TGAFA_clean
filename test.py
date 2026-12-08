import argparse
import os

os.environ["OMP_NUM_THREADS"] = "3"

import pprint
import torch

from dataloader import MATKind
from Logger import get_logger
from metrics import valid
from Network import Network
from train import resolve_batch_size, setup_seed


def parse_args():
    """解析模型评价所需的命令行参数。

    返回:
        解析后的命令行参数。
    """
    parser = argparse.ArgumentParser(description="test")
    parser.add_argument("--dataset", default="Synthetic3d", help="数据集名称")
    parser.add_argument("--feature_dim", default=256, type=int, help="低级特征维度")
    parser.add_argument(
        "--high_feature_dim",
        default=128,
        type=int,
        help="高级特征维度",
    )
    parser.add_argument(
        "--spe_feature_dim",
        default=128,
        type=int,
        help="特定特征维度",
    )
    parser.add_argument("--seed", default=10, type=int, help="种子")
    return parser.parse_args()


def pack_metrics(result):
    """格式化评价指标以便写入日志。

    参数:
        result: 元组 ``(NMI, ARI, ACC, PUR)``。

    返回:
        保留三位小数的指标字典。
    """
    nmi, ari, acc, pur = result
    return {
        "nmi": round(nmi, 3),
        "ari": round(ari, 3),
        "acc": float(round(acc, 3)),
        "pur": float(round(pur, 3)),
    }


def main():
    """加载已训练模型并评价本体的全部输出分支。"""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MATKind(args.dataset, "./data")
    setup_seed(args.seed)

    model = Network(
        dataset.num_views,
        dataset.get_dims(),
        args.feature_dim,
        args.high_feature_dim,
        args.spe_feature_dim,
    ).to(device)
    state = torch.load(
        f"./models_train/{args.dataset}.pth",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()

    batch_size = resolve_batch_size(len(dataset))
    info = {
        "备注": "已训练模型测试融合比例",
        "mix_metric(Z_uni)": pack_metrics(
            valid(model, device, dataset, batch_size, 3, seed=args.seed)
        ),
        "con_metric(cf)": pack_metrics(
            valid(model, device, dataset, batch_size, 2, seed=args.seed)
        ),
        "spe_final(ss)": pack_metrics(
            valid(model, device, dataset, batch_size, 1, seed=args.seed)
        ),
    }

    logger = get_logger(args.dataset, "logs_test")
    logger.info(pprint.pformat(info, width=80, sort_dicts=False))


if __name__ == "__main__":
    main()
