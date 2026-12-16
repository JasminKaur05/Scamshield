import io
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = DATA_DIR / "SMSSpamCollection"


def download_sms():
    DATA_DIR.mkdir(exist_ok=True)

    if TARGET.exists():
        print(f"Already exists: {TARGET}")
        return

    print("Downloading UCI SMS Spam Collection...")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(DATA_DIR)

    with open(TARGET, encoding="utf-8") as f:
        n_rows = sum(1 for _ in f)
    print(f"Saved {TARGET} ({n_rows} rows)")


if __name__ == "__main__":
    download_sms()