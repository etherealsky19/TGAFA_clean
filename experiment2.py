"""实验二。仅加载实验一的权重，分析全量样本的有向余弦近邻。"""
import argparse
import csv
import json
from pathlib import Path

import torch
from dataloader import MATKind
from diagnostics import neighbors
from metrics import extract
from Network import Network


def compare(old, new, y):
    match = old[:, :, None] == new[:, None, :]
    keep = match.any(2)
    added = ~match.any(1)
    before = y[old] == y[:, None]
    after = y[new] == y[:, None]

    def purity(mask):
        return mask.double().mean().item() if mask.numel() else None

    gain, loss = purity(after[added]), purity(before[~keep])
    return dict(edges=old.numel(), changed=int(added.sum()), retention=purity(keep),
                before=purity(before), after=purity(after), retained=purity(before[keep]),
                added=gain, dropped=loss, gap=None if gain is None else gain - loss,
                delta=purity(after) - purity(before))


def analyze(folder, dataset, seed, device):
    cfg = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    if (cfg["n"], cfg["dims"], cfg["seed"], cfg["classes"]) != (
            len(dataset), list(dataset.get_dims()), seed, dataset.num_classes):
        raise ValueError(f"{folder} 数据或种子不匹配")
    model = Network(dataset.num_views, dataset.get_dims(), cfg["feature_dim"],
                    cfg["high_feature_dim"]).to(device)
    graphs = {}
    for mode in ("freeze", "tune"):
        state = torch.load(folder / f"{mode}.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        feats = extract(model, device, dataset, cfg["eval_batch"] or len(dataset))
        graphs[mode] = {"z": neighbors(feats["z"]), "zh": neighbors(feats["zh"])}
        for i, view in enumerate(feats["z"].chunk(dataset.num_views, dim=1), 1):
            graphs[mode][f"z{i}"] = neighbors(view)

    y = torch.as_tensor(dataset.Y.reshape(-1), dtype=torch.long)
    frozen, tuned = graphs["freeze"], graphs["tune"]
    for key in frozen:
        yield "freeze_to_tune", key, compare(frozen[key], tuned[key], y)
    for mode, graph in graphs.items():
        yield "z_to_zh", mode, compare(graph["z"], graph["zh"], y)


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
        for seed in args.seeds:
            folder = root / f"{name}_{seed}"
            for mode in ("freeze", "tune"):
                if not (folder / f"{mode}.pth").is_file():
                    parser.error(f"缺少 {folder}/{mode}.pth，请在保留权重的训练机器上运行")
        dataset = MATKind(name, args.data_dir)
        for seed in args.seeds:
            folder = root / f"{name}_{seed}"
            for change, key, values in analyze(folder, dataset, seed, device):
                rows.append(dict(dataset=name, seed=seed, change=change, feature=key, **values))
                print(name, seed, change, key, f"delta={values['delta']:+.4f}")
    output = root / "experiment2.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)
