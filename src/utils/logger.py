"""简单日志记录器，支持控制台与文件双输出。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any


def setup_logger(
    name: str = "analysis",
    level: str = "INFO",
    log_format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    log_file: str | Path | None = None,
) -> logging.Logger:
    """
    创建并配置日志记录器。

    Parameters
    ----------
    name : str
        日志记录器名称，通常使用模块名。
    level : str
        日志级别，如 INFO、DEBUG、WARNING。
    log_format : str
        日志输出格式字符串。
    log_file : str | Path | None
        可选的日志文件路径；若提供则同时写入文件。

    Returns
    -------
    logging.Logger
        配置完成的日志记录器实例。
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger_from_config(config: dict[str, Any], name: str = "analysis") -> logging.Logger:
    """
    根据 config.yaml 中的 logging 节创建日志记录器。

    Parameters
    ----------
    config : dict
        完整配置字典。
    name : str
        日志记录器名称。

    Returns
    -------
    logging.Logger
        配置完成的日志记录器。
    """
    log_cfg = config.get("logging", {})
    return setup_logger(
        name=name,
        level=log_cfg.get("level", "INFO"),
        log_format=log_cfg.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
        log_file=log_cfg.get("file"),
    )
