import numpy as np
import scipy.io
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


class MultiViewDataset(Dataset):
    """存储归一化后的多视图样本及标签。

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
        for v in range(self.num_views):
            self.X[v] = self.normalize(data_X[v])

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

    @staticmethod
    def normalize(x, minimum=0):
        """归一化特征矩阵。

        参数:
            x: 形状为 ``(样本数, 特征数)`` 的特征矩阵。
            minimum: 输出范围下界。零表示 ``(0, 1)``，非零表示
                ``(-1, 1)``。

        返回:
            归一化后的特征矩阵。
        """
        value_range = (0, 1) if minimum == 0 else (-1, 1)
        return MinMaxScaler(value_range).fit_transform(x)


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
