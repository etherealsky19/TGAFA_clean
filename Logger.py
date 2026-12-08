import os
import logging


def get_logger(name, directory):
    """创建同时输出到控制台和文件的日志记录器。

    参数:
        name: 日志记录器名称，同时作为日志文件名。
        directory: 日志文件保存目录。

    返回:
        配置完成的 ``logging.Logger`` 实例。
    """
    os.makedirs(f"./{directory}", exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        filename = f"./{directory}/{name}.log"
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(filename, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    return logger
