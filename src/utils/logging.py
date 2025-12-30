"""
Logging Configuration

Setup structured logging for the project.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[Path] = None,
    console: bool = True,
    file_logging: bool = True,
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> None:
    """
    Configure logging for the project.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Directory for log files
        console: Enable console output
        file_logging: Enable file logging
        rotation: Log file rotation size
        retention: Log file retention period
    """
    # Remove default handler
    logger.remove()

    # Console logging
    if console:
        logger.add(
            sys.stderr,
            level=level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                "<level>{message}</level>"
            ),
            colorize=True,
        )

    # File logging
    if file_logging and log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        # General log
        logger.add(
            log_dir / "app.log",
            level=level,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | "
                "{level: <8} | "
                "{name}:{function}:{line} - "
                "{message}"
            ),
            rotation=rotation,
            retention=retention,
        )

        # Error log (separate file for errors only)
        logger.add(
            log_dir / "error.log",
            level="ERROR",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | "
                "{level: <8} | "
                "{name}:{function}:{line} - "
                "{message}\n{exception}"
            ),
            rotation=rotation,
            retention=retention,
        )

        # Training log (for training-specific messages)
        logger.add(
            log_dir / "training.log",
            level="DEBUG",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | "
                "{level: <8} | "
                "{message}"
            ),
            filter=lambda record: "training" in record["extra"].get("tags", []),
            rotation=rotation,
            retention=retention,
        )

    logger.info(f"Logging configured: level={level}, console={console}, file={file_logging}")


def get_training_logger():
    """Get a logger specifically for training messages."""
    return logger.bind(tags=["training"])


def get_evaluation_logger():
    """Get a logger specifically for evaluation messages."""
    return logger.bind(tags=["evaluation"])
