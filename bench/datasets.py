"""Real benchmark datasets, downloaded once into a cache directory."""
import gzip
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "nearfield"
FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
SPACY = ("https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.7.1/"
         "en_core_web_lg-3.7.1-py3-none-any.whl")


def fetch(url):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def fashion_images(split):
    raw = gzip.decompress(fetch(f"{FASHION}{split}-images-idx3-ubyte.gz").read_bytes())
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28)


def fashion_labels(split):
    raw = gzip.decompress(fetch(f"{FASHION}{split}-labels-idx1-ubyte.gz").read_bytes())
    return np.frombuffer(raw, np.uint8, offset=8)


def fashion():
    """60,000 product photos as 784-d pixel vectors, 10,000 held-out queries, L2."""
    flat = [fashion_images(s).reshape(-1, 784).astype("f4") for s in ("train", "t10k")]
    return flat[0], flat[1], "l2"


def words():
    """513,157 English word embeddings (300-d, spaCy en_core_web_lg), 1,000 held out as queries, cosine."""
    with zipfile.ZipFile(fetch(SPACY)) as z:
        name = next(n for n in z.namelist() if n.endswith("vocab/vectors"))
        x = np.load(io.BytesIO(z.read(name)))
    x = x[np.linalg.norm(x, axis=1) > 0]
    held = np.random.default_rng(0).choice(len(x), 1000, replace=False)
    mask = np.ones(len(x), bool)
    mask[held] = False
    return x[mask].astype("f4"), x[held].astype("f4"), "cosine"


DATASETS = {"fashion": fashion, "words": words}
