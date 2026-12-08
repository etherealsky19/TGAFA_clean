import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """将单个视图编码为潜在表示。

    参数:
        input_dim: 输入特征维度。
        feature_dim: 输出潜在特征维度。
    """

    def __init__(self, input_dim, feature_dim):
        """初始化编码器。

        参数:
            input_dim: 输入特征维度。
            feature_dim: 输出潜在特征维度。
        """
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

    def forward(self, x):
        """编码一个批次的样本。

        参数:
            x: 形状为 ``(batch_size, input_dim)`` 的输入张量。

        返回:
            形状为 ``(batch_size, feature_dim)`` 的潜在表示。
        """
        return self.encoder(x)


class Decoder(nn.Module):
    """从潜在表示重构单个视图。

    参数:
        input_dim: 重构后的特征维度。
        feature_dim: 输入潜在特征维度。
    """

    def __init__(self, input_dim, feature_dim):
        """初始化解码器。

        参数:
            input_dim: 重构后的特征维度。
            feature_dim: 输入潜在特征维度。
        """
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim),
        )

    def forward(self, x):
        """解码潜在表示。

        参数:
            x: 形状为 ``(batch_size, feature_dim)`` 的潜在张量。

        返回:
            形状为 ``(batch_size, input_dim)`` 的重构特征。
        """
        return self.decoder(x)


def build_s_cat(ss_list: list[torch.Tensor]):
    """等权拼接归一化后的视图特征。

    参数:
        ss_list: 每个视图对应一个形状为 ``(N, D_s)`` 的特征张量。

    返回:
        归一化后的等权拼接特征。
    """
    normalized = [F.normalize(s, dim=1) for s in ss_list]
    return F.normalize(torch.cat(normalized, dim=1), dim=1)


class Network(nn.Module):
    """包含一致分支和特定分支的多视图自编码网络。

    参数:
        view: 视图数量。
        dims: 每个视图的输入特征维度。
        feature_dim: 每个编码器输出的公共潜在维度。
        high_feature_dim: 一致投影的输出维度。
        spe_feature_dim: 特定投影的输出维度。
    """

    def __init__(
        self,
        view: int,
        dims: list[int],
        feature_dim: int,
        high_feature_dim: int,
        spe_feature_dim: int,
    ):
        """初始化全部编码器、解码器和投影头。

        参数:
            view: 视图数量。
            dims: 每个视图的输入特征维度。
            feature_dim: 每个编码器输出的维度。
            high_feature_dim: 一致特征维度。
            spe_feature_dim: 特定特征维度。
        """
        super().__init__()
        self.view = view
        self.encoders = nn.ModuleList([Encoder(dims[v], feature_dim) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(dims[v], feature_dim) for v in range(view)])
        self.consistency_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(high_feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, high_feature_dim),
            )
            for _ in range(view)
        ])
        self.specificity_layers = nn.ModuleList(
            [nn.Linear(feature_dim, spe_feature_dim) for _ in range(view)]
        )
        self.fusion_layer = nn.Linear(high_feature_dim * view, high_feature_dim)

    # def forward(self, xs: dict[int, torch.Tensor]):
    #     """执行多视图前向计算。
    #
    #     参数:
    #         xs: 从视图编号映射到对应输入批次的字典。
    #
    #     返回:
    #         包含一致特征、融合特征、重构特征和特定特征的元组。
    #     """
    #     hs, xrs, ss = [], [], []
    #     for v in range(self.view):
    #         z = self.encoders[v](xs[v])
    #         s = self.specificity_layers[v](z)
    #         hs.append(self.consistency_layers[v](s))
    #         ss.append(s)
    #         xrs.append(self.decoders[v](z))
    #     cf = self.fusion_layer(torch.cat(ss, dim=1))
    #     return hs, cf, xrs, ss

    def forward_pre(self, xs: dict[int, torch.Tensor]):
        """执行多视图前向计算。

        参数:
            xs: 从视图编号映射到对应输入批次的字典。

        返回:
            包含一致特征、融合特征、重构特征和特定特征的元组。
        """
        xrs= []
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            xrs.append(self.decoders[v](z))
        return xrs

    def forward_spe(self, xs: dict[int, torch.Tensor]):
        """执行多视图前向计算。

        参数:
            xs: 从视图编号映射到对应输入批次的字典。

        返回:
            包含一致特征、融合特征、重构特征和特定特征的元组。
        """
        ss,xrs = [],[]
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            s = self.specificity_layers[v](z)
            xrs.append(self.decoders[v](z))
            ss.append(s)
        return ss,xrs

    def forward_con(self, xs: dict[int, torch.Tensor]):
        """执行多视图前向计算。

        参数:
            xs: 从视图编号映射到对应输入批次的字典。

        返回:
            包含一致特征、融合特征、重构特征和特定特征的元组。
        """
        hs,ss =  [],[]
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            s = self.specificity_layers[v](z)
            hs.append(self.consistency_layers[v](s))
            ss.append(s)
        cf = self.fusion_layer(torch.cat(ss, dim=1))
        return hs,cf,ss
