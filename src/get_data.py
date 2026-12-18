"""
Get the dataset when 'dvc pull' isn't possible (e.g. on GitHub Actions, or a computer
that can't reach the DVC remote). Downloads the public copy, then checks its fingerprint
matches the version DVC tracks, so we know it's exactly the same data.

Run:  python -m src.get_data
"""

import sys

from src.preprocess import load_config, load_data
from src.train import get_data_version


def main():
    data_cfg = load_config()["data"]
    load_data(data_cfg["path"], data_cfg["source_url"])
    dvc_md5, file_md5 = get_data_version(data_cfg["dvc_file"], data_cfg["path"])

    print(f"DVC version: {dvc_md5}")
    print(f"File loaded: {file_md5}")
    if dvc_md5 != file_md5:
        print("The data file does not match the version tracked by DVC.")
        sys.exit(1)
    print("Data matches the DVC-tracked version.")


if __name__ == "__main__":
    main()
