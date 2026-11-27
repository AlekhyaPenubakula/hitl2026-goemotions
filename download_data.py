"""Download the GoEmotions files into the data folder (only needed if data/ is empty)."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
FILES = ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt", "sentiment_mapping.json"]

data = Path(__file__).resolve().parent / "data"
data.mkdir(exist_ok=True)
for name in FILES:
    urlretrieve(BASE + name, data / name)
    print("downloaded", name)