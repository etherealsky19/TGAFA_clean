import subprocess
import sys
import time
from pathlib import Path


DATA_DIR = Path("./data")

# 手动配置需要运行的数据集：增删或注释列表中的名称即可。
DATASETS = ['100leaves',
            'ALOI-100',
            'BDGP',
            'BRCA',
            'Caltech5V',
            'COIL20',
            'Cora',
            'Dermatology',
            'DHA',
            'Digits-6V',
            'Fashion',
            'LandUse21',
            'LGG',
            'MNIST_USPS',
            'MSRCV1',
            'NGs',
            'Out-Scene',
            'prokaryotic',
            'RGB-D',
            'Scene15',
            'STL-10',
            'Synthetic3d',
            'WebKB',
            'Wikipedia'
    ]
#10, 42, 181, 3047, 2026
SEEDS = [10, 42, 181, 3047, 2026]


def run_dataset(dataset, seed):
    """运行一个数据集和一个随机种子。

    参数:
        dataset: 数据集名称。
        seed: 随机种子。

    返回:
        训练成功时返回 ``True``，否则返回 ``False``。
    """
    started_at = time.time()
    command = [
        sys.executable,
        "train.py",
        "--dataset",
        dataset,
        "--seed",
        str(seed),
    ]
    result = subprocess.run(command)
    elapsed = time.time() - started_at
    if result.returncode != 0:
        print(
            f"[异常退出] {dataset} (seed={seed}) "
            f"耗时 {elapsed:.1f}s，返回码={result.returncode}"
        )
        return False
    print(f"[完成] {dataset} (seed={seed}) 耗时 {elapsed:.1f}s")
    return True


def main():
    """按配置运行数据集与随机种子组合。"""
    started_at = time.time()
    for dataset in DATASETS:
        mat_path = DATA_DIR / f"{dataset}.mat"
        if not mat_path.exists():
            print(f"[跳过] 未找到 {mat_path}")
            continue
        for seed in SEEDS:
            print(
                f"\n==================== 开始训练: {dataset} "
                f"(seed={seed}) ===================="
            )
            run_dataset(dataset, seed)

    elapsed_minutes = (time.time() - started_at) / 60
    print(
        f"\n全部运行结束，总耗时 {elapsed_minutes:.1f} 分钟。"
        "日志已保存至 ./logs/"
    )


if __name__ == "__main__":
    main()
