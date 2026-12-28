"""Small rotating file logger for the headless collector.

Asking for a logger does not open a file; the process entry point chooses one
with `log_to`. Opening collector.log on import meant the desktop app, which
imports these modules too, held it as well -- and two processes cannot share a
rotating log on Windows (see config.desktop_log_path).
"""

import logging
from logging.handlers import RotatingFileHandler

from . import config


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_to(path, *names: str) -> logging.Handler | None:
    """Send the named loggers to one rotating file, or None if it can't be opened."""
    try:
        config.app_dir().mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path, maxBytes=config.LOG_MAX_BYTES,
            backupCount=config.LOG_BACKUPS, encoding="utf-8",
        )
    except OSError:
        return None                     # an unwritable profile must not stop the process
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    ))
    for name in names:
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
    return handler
