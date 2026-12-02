"""Optional Kaggle download helper; downloaded files stay beside this script."""

from pathlib import Path
import shutil


def main():
    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit("Install the optional downloader dependency with: python -m pip install kagglehub") from error

    destination = Path(__file__).resolve().parent
    source = Path(kagglehub.dataset_download("mrwellsdavid/unsw-nb15"))
    required = ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Downloaded Kaggle dataset is missing: {', '.join(missing)}")
    for name in required:
        shutil.copy2(source / name, destination / name)
        print(f"Dataset ready: {destination / name}")


if __name__ == "__main__":
    main()