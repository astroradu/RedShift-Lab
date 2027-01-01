from pathlib import Path

from platformdirs import user_data_dir


def app_data_dir() -> Path:
    return Path(user_data_dir("redshift-lab-python", appauthor=False, ensure_exists=True))
