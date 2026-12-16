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

    def forward(self, cf, h, view_s, k=10):
        """计算基于多视图共同近邻的多正样本对比损失。

        参数:
            cf: 形状为 ``(N, D)`` 的融合一致特征。
            h: 单个视图形状为 ``(N, D)`` 的一致特征。
            view_s: 一致阶段各视图特定特征组成的序列，每个张量形状为
                ``(N, D_s)``。
            k: 每个视图保留的近邻总数，包括样本自身；训练时应取
                ``batch_size // num_classes``。

        返回:
            标量形式的对比损失。
        """
        N = h.size(0)
        if N < 2:
            return h.sum() * 0
        if view_s is None or len(view_s) == 0:
            raise ValueError("view_s 不能为空")

        h_norm = F.normalize(h, dim=1)
        cf_norm = F.normalize(cf, dim=1)
        logits = torch.matmul(h_norm, cf_norm.T) / self.temperature

        # k_pos 包含样本自身，因此每个视图仅需额外搜索 k_pos - 1 个非自身近邻
        k_pos = max(1, min(int(k), N))
        neighbor_k = min(k_pos - 1, N - 1)
        common_mask = torch.ones(
            (N, N),
            dtype=torch.bool,
            device=h.device,
        )

        with torch.no_grad():
            for s in view_s.values():
                if s.size(0) != N:
                    raise ValueError("view_s 中每个张量的 batch 大小必须与 h 一致")

                s_distance = self._neighbor_distance(s.detach())
                topk_mask = torch.zeros(
                    (N, N),
                    dtype=torch.bool,
                    device=h.device,
                )

                if neighbor_k > 0:
                    s_distance_off = s_distance.clone()
                    s_distance_off.fill_diagonal_(float("inf"))
                    topk_idx = s_distance_off.topk(
                        neighbor_k,
                        dim=1,
                        largest=False,
                    ).indices
                    topk_mask.scatter_(1, topk_idx, True)

                # 同一视图中的样本自身始终保留，随后各视图掩码逐元素相乘
                topk_mask.fill_diagonal_(True)
                common_mask &= topk_mask

        positive_count = common_mask.sum(dim=1, keepdim=True)
        positive_weights = common_mask.float() / positive_count.clamp_min(1)
        log_prob = F.log_softmax(logits, dim=1)
        return -(positive_weights * log_prob).sum(dim=1).mean()

    # def forward(self, cf,h):
    #     """
    #     对比学习损失
    #     Args:
    #         h: 每个视图的一致特征
    #         cf: 经过注意力融合的融合一致特征
    #
    #     Returns:
    #
    #     """
    #     N = h.size(0)
    #     h = F.normalize(h, dim=1)
    #     cf = F.normalize(cf, dim=1)
    #     logits = torch.matmul(h, cf.T) / self.temperature
    #     labels = torch.arange(N, device=h.device)
    #     return F.cross_entropy(logits, labels)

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
