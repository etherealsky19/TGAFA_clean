import numpy as np
import scipy.io
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from torch.utils.data import Dataset


# 未列出的数据集默认所有视图使用 minmax。
_VIEW_STRATEGIES = {
    "BDGP": ("minmax", "identity"),
    "Cora": ("identity", "identity", "identity", "identity"),
    "NGs": ("tfidf", "tfidf", "tfidf"),
    "WebKB": ("identity", "identity"),
    "Dermatology": ("onehot", "onehot"),
}


def _tfidf(x):
    """对非负稀疏文本或二元特征计算词频—逆文档频率权重。"""
    transformer = TfidfTransformer(
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True,
    )
    return transformer.fit_transform(x).toarray()


def _minmax(x):
    """将每个视图的每个特征缩放到 ``[0, 1]``。"""
    return MinMaxScaler((0.0, 1.0)).fit_transform(x)


def _one_hot_encode(x):
    """将类别特征转换为独热编码。"""
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32,
    )
    return encoder.fit_transform(x)


class MultiViewDataset(Dataset):
    """存储预处理后的多视图样本及标签。

    参数:
        data_name: 数据集名称。
        data_X: 第一维表示视图编号的类数组容器。
        data_Y: 真实标签。
    """

    def __init__(self, data_name: str, data_X: np.ndarray, data_Y: np.ndarray):
        """初始化数据集。

        参数:
            data_name: 数据集名称。
            data_X: 第一维表示视图编号的类数组容器。
            data_Y: 真实标签。
        """
        super().__init__()
        self.data_name = data_name

        self.X = {}
        self.num_views = data_X.shape[0]
        strategies = _VIEW_STRATEGIES.get(
            data_name,
            ("minmax",) * self.num_views,
        )
        if len(strategies) != self.num_views:
            raise ValueError(
                f"{data_name} 配置了 {len(strategies)} 个视图策略，"
                f"但实际包含 {self.num_views} 个视图"
            )

        for v in range(self.num_views):
            x = np.asarray(data_X[v])
            if strategies[v] == "identity":
                self.X[v] = x
            elif strategies[v] == "minmax":
                self.X[v] = _minmax(x)
            elif strategies[v] == "tfidf":
                self.X[v] = _tfidf(x)
            elif strategies[v] == "onehot":
                self.X[v] = _one_hot_encode(x)
            else:
                raise ValueError(f"未知的视图预处理策略: {strategies[v]}")

        self.Y = np.squeeze(data_Y)
        if np.min(self.Y) == 1:
            self.Y = self.Y - 1
        self.Y = self.Y.astype(dtype=np.int64)
        self.num_classes = len(np.unique(self.Y))

    def __getitem__(self, index):
        """返回一个样本的全部视图。

        参数:
            index: 样本索引。

        返回:
            包含逐视图数据字典、标签和索引的元组。
        """
        data = {}
        for view in range(self.num_views):
            data[view] = self.X[view][index].astype(np.float32)
        target = self.Y[index]
        return data, target, index

    def __len__(self):
        """返回样本数量。"""
        return len(self.X[0])

    def get_dims(self):
        """返回每个视图的特征维度。

        返回:
            每个视图对应一个特征维度的列表。
        """
        return [self.X[view].shape[1] for view in range(self.num_views)]

def MATKind(dataset_name: str, path: str):
    """加载 MATLAB 格式的多视图数据集。

    参数:
        dataset_name: 不包含 ``.mat`` 后缀的数据集文件名。
        path: 数据集所在目录。

    返回:
        已初始化的 ``MultiViewDataset`` 实例。
    """
    data_path = f"{path}/{dataset_name}.mat"
    data = scipy.io.loadmat(data_path)
    return MultiViewDataset(dataset_name, data["X"][0], data["Y"])
