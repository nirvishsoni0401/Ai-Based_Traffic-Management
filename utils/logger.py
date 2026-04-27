"""
utils/logger.py — Centralised Loguru logger.
"""
import sys
from loguru import logger
from config import LOGS_DIR

logger.remove()

# Console: color, concise
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{module}</cyan> - {message}",
    level="INFO",
)

# File: full detail, rotating
logger.add(
    LOGS_DIR / "traffic_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="7 days",
    compression="gz",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {module}:{function}:{line} - {message}",
)

__all__ = ["logger"]
