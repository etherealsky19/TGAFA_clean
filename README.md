# TGAFA_clean 轻量基线

在本目录运行。保留原仓库 MAT 结构、视图预处理、模型参数键名及默认训练目标。Python 3.10+，PyTorch 2.1+，NumPy、SciPy、scikit-learn 1.2+。X 为 1×V 的 MATLAB cell 数组，各视图为 N×D；Y 为 N 个标签。数据和模型不随包分发。

```bash
python train.py --dataset BDGP
python test.py --dataset BDGP --checkpoint results/baseline/BDGP_10/freeze.pth
python run.py
```

第一行只训练原冻结基线。第二行也支持同结构旧 state_dict，通过 --checkpoint 指定路径。第三行是快速配对实验，与旧版 run.py 的大批量运行范围不同。详见 [实验计划](EXPERIMENT_PLAN.md)。

- 训练可选 --mode tune，或用 --compare 同起点运行 freeze 和 tune。--probe 只记录诊断。共同正例权重每批只建一次。默认不增加额外损失。
- --eval_batch 256 可降低评估显存，完整特征收集后统一做 KMeans。训练 --batch_size 的变化会改变优化问题。--n_init 0 取原仓库默认次数，复测短跑模型请显式指定 --n_init 5。
- 每次训练在 results/标签/数据集_种子/ 下保存 args.json、metrics.csv 和对应的 .pth，开启探针时另存 gradients.csv。用新的 --tag 区分设置，同名文件会覆盖。脚本不会改写旧 models/。run.py 的 paired.csv 只包含当次调用，使用相同 tag 重跑部分数据时注意覆盖。
- 建议在新目录对照合并。原 Logger.py 未改动，保留供旧脚本使用。主脚本改用结构化 CSV 和 JSON。诊断可单独移除调用，不影响模型结构。
