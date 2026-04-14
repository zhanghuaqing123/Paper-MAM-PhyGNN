import logging
import os
from typing import Optional


class Logger:
    def __init__(self, name: str, file: Optional[str] = None):
        logger_name = f"paper_mam_phygnn.{name}.{file or 'stdout'}"
        self._logger = logging.getLogger(logger_name)
        if self._logger.handlers:
            return

        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")

        if file is None:
            handler = logging.StreamHandler()
        else:
            log_dir = os.path.dirname(file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            handler = logging.FileHandler(file, encoding="utf-8")

        handler.setFormatter(formatter)
        self._logger.addHandler(handler)

    def info(self, message):
        self._logger.info(message)

    def warning(self, message):
        self._logger.warning(message)

    def warn(self, message):
        self.warning(message)

    def error(self, message):
        self._logger.error(message)
