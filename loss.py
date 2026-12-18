import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """定义一致对比损失和局部流形损失。"""

    def __init__(self, neighbor_metric="euclidean"):
        """初始化对比损失。

        参数:
            neighbor_metric: 构造近邻图时使用的距离度量，可选
                ``"euclidean"`` 或 ``"cosine"``。
        """
        super().__init__()
        self.temperature = 0.5
        if neighbor_metric not in {"euclidean", "cosine"}:
            raise ValueError("neighbor_metric 必须是 'euclidean' 或 'cosine'")
        self.neighbor_metric = neighbor_metric

    def _neighbor_distance(self, x):
        """计算样本间距离，数值越小表示样本越接近。"""
        x = x.float()
        if self.neighbor_metric == "euclidean":
            return torch.cdist(x, x, p=2)

        x_norm = F.normalize(x, dim=1)
        return (1.0 - torch.matmul(x_norm, x_norm.T)).clamp_(0.0, 2.0)

    @torch.no_grad()
    def common_weights(self, view_s, k):
        """同一批次只计算一次原始视图近邻交集，保留自身。"""
        x = view_s[0]
        n = x.size(0)
        common = torch.ones((n, n), dtype=torch.bool, device=x.device)
        for s in view_s.values():
            dist = self._neighbor_distance(s)
            dist.fill_diagonal_(torch.inf)
            indices = dist.topk(max(1, min(k, n)) - 1, dim=1, largest=False).indices
            mask = torch.zeros_like(common).scatter_(1, indices, True)
            mask.fill_diagonal_(True)
            common &= mask
        return common.float() / common.sum(dim=1, keepdim=True)

    def forward(self, cf, h, view_s=None, k=10, weights=None):
        if weights is None:
            weights = self.common_weights(view_s, k)
        logits = F.normalize(h, dim=1) @ F.normalize(cf, dim=1).T
        return -(weights * F.log_softmax(logits / self.temperature, dim=1)).sum(dim=1).mean()

    def forward_spe(self, feat, ref_feat, k):
        """计算局部流形保持损失。

        参数:
            feat: 需要优化局部结构的特征。
            ref_feat: 用于构建近邻图的参考特征,使用原始特征x
            k: 近邻数量。

        返回:
            标量形式的局部流形损失。

        异常:
            ValueError: ``feat`` 与 ``ref_feat`` 的批次大小不一致时抛出。
        """
        N = feat.size(0)
        if N < 2:
            return feat.sum() * 0
        if ref_feat.size(0) != N:
            raise ValueError("feat 和 ref_feat 的 batch 大小必须一致")

        #构造原始特征的样本间近邻图
        k = max(1, min(int(k), N - 1))
        with torch.no_grad():
            x_knn = ref_feat.detach().reshape(N, -1).float()
            d_mat = self._neighbor_distance(x_knn)
            #对角线无穷大防止topk取自己
            d_mat.fill_diagonal_(float("inf"))
            _, indices = d_mat.topk(k, dim=1, largest=False)
            #将topk位置修改为true
            in_topk = torch.zeros((N, N), dtype=torch.bool, device=feat.device).scatter_(1, indices, True)
            #确认哪些位置是互近邻
            mutual_mask = (in_topk & in_topk.t()).gather(1, indices)
            #互近邻权重为1，其他非互近邻的邻居权重为0.5
            mutual_w = torch.where(mutual_mask, 1.0, 0.5)
            #仅按互近邻关系分配邻居权重
            edge_w = mutual_w / (mutual_w.sum(dim=1, keepdim=True) + 1e-8)

        feat_norm = F.normalize(feat, dim=1)
        similarity = feat_norm @ feat_norm.T
        self_mask = torch.eye(N, dtype=torch.bool, device=feat.device)
        logits = (similarity / self.temperature).masked_fill(self_mask, float("-inf"))

        log_prob = F.log_softmax(logits, dim=1)
        #收集邻居对应的log_softmax损失并用互近邻权重加和然后取批次平均
        return -(log_prob.gather(1, indices) * edge_w).sum(dim=1).mean()
