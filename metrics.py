import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, accuracy_score
from Network import build_s_cat


def cluster_acc(y_true, y_pred):
    """在最优标签匹配后计算聚类准确率。

    参数:
        y_true: 真实标签。
        y_pred: 预测簇标签。

    返回:
        最优匹配后的聚类准确率。

    异常:
        ValueError: 真实标签与预测标签长度不一致时抛出。
    """
    y_true = y_true.astype(np.int64)
    if y_pred.size != y_true.size:
        raise ValueError("预测标签和真实标签大小不匹配")
    num_labels = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((num_labels, num_labels), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    row, col = linear_sum_assignment(w.max() - w)
    return w[row, col].sum() / y_pred.size


def purity(y_true, y_pred):
    """计算聚类纯度。

    参数:
        y_true: 真实标签。
        y_pred: 预测簇标签。

    返回:
        取值范围为 ``[0, 1]`` 的纯度。
    """
    labels = np.unique(y_true)
    mapped_labels = np.searchsorted(labels, y_true)
    bins = np.arange(len(labels) + 1)
    predicted_labels = np.zeros_like(y_true)
    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(mapped_labels[y_pred == cluster], bins=bins)
        predicted_labels[y_pred == cluster] = hist.argmax()
    return accuracy_score(mapped_labels, predicted_labels)


def evaluate(label, pred):
    """使用四个标准指标评价预测簇。

    参数:
        label: 真实标签。
        pred: 预测簇标签。

    返回:
        元组 ``(NMI, ARI, ACC, PUR)``。
    """
    return (
        normalized_mutual_info_score(label, pred),
        adjusted_rand_score(label, pred),
        cluster_acc(label, pred),
        purity(label, pred),
    )


@torch.no_grad()
def extract(model, device, dataset, batch_size):
    """按样本顺序分批提取，聚类仍使用完整数据。"""
    model.eval()
    chunks = []
    for xs, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        xs = {v: x.to(device) for v, x in xs.items()}
        hs, cf, zs = model.forward_con(xs)
        chunks.append([build_s_cat(zs).cpu(), build_s_cat(hs).cpu(), normalize(cf, dim=1).cpu()])
    z, h, cf = [torch.cat(items) for items in zip(*chunks)]
    return {"z": z, "h": h, "cf": cf, "zh": torch.cat([z, h], dim=1)}


def cluster(feature, dataset, seed, n_init=0):
    count = n_init or (20 if len(dataset) > 5000 else 50)
    pred = KMeans(n_clusters=dataset.num_classes, n_init=count, random_state=seed).fit_predict(feature.numpy())
    return evaluate(dataset.Y.reshape(-1), pred)


def valid(model, device, dataset, batch_size, stage, seed=10):
    features = extract(model, device, dataset, batch_size)
    return cluster(features[{1: "z", 2: "zh"}[stage]], dataset, seed)
