"""同一初始化下比较冻结和解冻，输出每个种子的配对差值。"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def summarize(folder, name, seed):
    with (folder / f"{name}_{seed}" / "metrics.csv").open(encoding="utf-8-sig") as f:
        scores = {(r["mode"], r["feature"]): r for r in csv.DictReader(f)}
    rows = []
    for metric in ("acc", "nmi", "ari", "pur"):
        def get(mode, key):
            return float(scores[mode, key][metric])

        rows.append(dict(
            dataset=name, seed=seed, metric=metric,
            before_z=get("spe", "z"),
            freeze_zh=get("freeze", "zh"), tune_zh=get("tune", "zh"),
            freeze_minus_tune=get("freeze", "zh") - get("tune", "zh"),
            tune_z_change=get("tune", "z") - get("spe", "z"),
            freeze_zh_minus_z=get("freeze", "zh") - get("spe", "z"),
            tune_knn10=float(scores["tune", "z"]["z_knn10"]),
        ))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["BDGP", "100leaves"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10])
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--eval_batch", default=0, type=int)
    args = parser.parse_args()
    for name in args.datasets:
        if not (Path(args.data_dir) / f"{name}.mat").is_file():
            parser.error(f"未找到 {name}.mat，请检查 --data_dir 和 --datasets")
    rows = []
    folder = Path("results") / args.tag
    for name in args.datasets:
        for seed in args.seeds:
            command = [
                sys.executable, str(Path(__file__).with_name("train.py")),
                "--dataset", name, "--seed", str(seed), "--data_dir", args.data_dir,
                "--tag", args.tag, "--compare", "--probe", "--eval_batch", str(args.eval_batch),
            ]
            if not args.full:
                command.extend(["--pre_epochs", "20", "--spe_epochs", "30",
                                "--con_epochs", "30", "--n_init", "5"])
            subprocess.run(command, check=True)
            rows.extend(summarize(folder, name, seed))
            with (folder / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    print(folder / "paired.csv")
