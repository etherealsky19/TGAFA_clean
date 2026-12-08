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
def valid(model, device, dataset, batch_size, stage, seed=10):
    """评价已训练模型的指定表征。

    参数:
        model: 已训练的多视图网络。
        device: 推理使用的设备。
        dataset: 多视图评价数据集。
        batch_size: 推理批次大小。
        stage: 特征选择器。``1`` 使用等权拼接特定特征，``2`` 使用 ``cf``，
            ``3`` 使用特定特征与一致特征的拼接结果。
        seed: KMeans 使用的随机种子。

    返回:
        元组 ``(NMI, ARI, ACC, PUR)``。
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    cf_list, labels = [], []
    hs_all = [[] for _ in range(dataset.num_views)]
    ss_all = [[] for _ in range(dataset.num_views)]

    for xs, y, _ in loader:
        xs = {v: xs[v].to(device) for v in range(dataset.num_views)}
        #_, cf, _, ss = model(xs)
        hs,cf,ss = model.forward_con(xs)
        cf_list.append(cf)
        for v in range(dataset.num_views):
            ss_all[v].append(ss[v])
            hs_all[v].append(hs[v])
        labels.append(y.reshape(-1).cpu())

    cf_full = torch.cat(cf_list, dim=0)
    ss_full = [torch.cat(sv, dim=0) for sv in ss_all]
    hs_full = [torch.cat(hv, dim=0) for hv in hs_all]

    if stage == 2:
        fea = normalize(cf_full, dim=1).cpu().numpy()
    elif stage == 1:
        fea = build_s_cat(ss_full).cpu().numpy()
    else:
        fea_s = build_s_cat(ss_full)
        fea_h = build_s_cat(hs_full)
        fea = torch.cat((fea_s, fea_h), dim=1).cpu().numpy()

    label = torch.cat(labels).numpy()
    n_init = 20 if len(dataset) > 5000 else 50
    pred = KMeans(n_clusters=dataset.num_classes, n_init=n_init, random_state=seed).fit_predict(fea)
    return evaluate(label, pred)
