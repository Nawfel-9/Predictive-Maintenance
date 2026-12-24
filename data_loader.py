"""Reads the NASA C-MAPSS files, part FD001. Downloads them if they are missing."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import config


def load_data():
    """Returns the training engines, the test engines, and the cycles left to each test engine."""
    folder = Path(config.DATA_FOLDER)
    paths = [folder / f"{name}_FD001.txt" for name in ("train", "test", "RUL")]
    if not all(path.exists() for path in paths):
        print(f"Downloading {config.DATA_URL}")
        with urllib.request.urlopen(config.DATA_URL) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(folder)

    def read(path, columns):
        return pd.read_csv(path, sep=r"\s+", header=None, names=columns)

    return read(paths[0], config.ALL_COLUMNS), read(paths[1], config.ALL_COLUMNS), read(paths[2], ["RUL"])
