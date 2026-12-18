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
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, feature_dim),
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
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, input_dim)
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
    """独立编码、共享投影、线性融合。"""

    def __init__(self, view, dims, feature_dim, high_feature_dim):
        super().__init__()
        self.view = view
        self.encoders = nn.ModuleList([Encoder(dims[v], feature_dim) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(dims[v], feature_dim) for v in range(view)])
        self.consistency_layers = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, high_feature_dim),
        )
        self.fusion_layer = nn.Linear(high_feature_dim * view, high_feature_dim)

    def encode(self, xs):
        return [self.encoders[v](xs[v]) for v in range(self.view)]

    def forward_pre(self, xs):
        return self.forward_spe(xs)[1]

    def forward_spe(self, xs):
        zs = self.encode(xs)
        return zs, [self.decoders[v](z) for v, z in enumerate(zs)]

    def forward_con(self, xs):
        zs = self.encode(xs)
        hs = [self.consistency_layers(z) for z in zs]
        cf = self.fusion_layer(torch.cat(hs, dim=1))
        return hs, cf, zs
