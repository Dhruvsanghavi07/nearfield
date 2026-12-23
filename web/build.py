"""Builds the static demo: index, product photos, held-out queries and the WebAssembly module.

    pip install . ziglang pillow && python web/build.py site
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import nearfield
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
from datasets import fashion_images, fashion_labels

DIM, COLS, ROWS, SCALE = 64, 25, 60, 2
QUERIES = 60


def pca(x, dim):
    mean = x.mean(0)
    _, vecs = np.linalg.eigh(np.cov((x - mean).T))
    basis = vecs[:, ::-1][:, :dim]
    return mean, basis


def sprite(images, path):
    """Packs 28x28 photos into one sheet, dark on white, upscaled so they stay smooth on screen."""
    sheet = np.full((ROWS * 28, COLS * 28), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, COLS)
        sheet[r * 28:r * 28 + 28, c * 28:c * 28 + 28] = 255 - im
    img = Image.fromarray(sheet)
    img.resize((img.width * SCALE, img.height * SCALE), Image.BICUBIC).save(path, quality=50, method=4)


def main(out):
    shutil.rmtree(out, ignore_errors=True)
    (out / "sheets").mkdir(parents=True)
    images, labels = fashion_images("train"), fashion_labels("train")
    test, test_labels = fashion_images("t10k"), fashion_labels("t10k")
    x = images.reshape(len(images), -1).astype("f4")
    mean, basis = pca(x, DIM)
    x = ((x - mean) @ basis).astype("f4")

    # First pass finds an order that keeps similar photos together, so each result page needs few sheets.
    first = nearfield.Index(DIM, storage="u8", M=8, ef_construction=200)
    first.add(x)
    first.reorder()
    order = first.labels()
    ix = nearfield.Index(DIM, storage="u8", M=8, ef_construction=200)
    ix.add(x[order])
    ix.save(str(out / "index.bin"))

    per = COLS * ROWS
    for s in range(0, len(order), per):
        sprite(images[order[s:s + per]], out / "sheets" / f"{s // per}.webp")
    pick = np.concatenate([np.flatnonzero(test_labels == c)[:QUERIES // 10] for c in range(10)])
    pick = pick.reshape(10, -1).T.ravel()
    sprite(test[pick], out / "sheets" / "q.webp")
    queries = ((test[pick].reshape(QUERIES, -1).astype("f4") - mean) @ basis).astype("f4")
    data = {"count": len(order), "dim": DIM, "cols": COLS, "rows": ROWS,
            "queries": np.round(queries, 2).tolist(), "queryClass": test_labels[pick].tolist(),
            "classes": "".join(map(str, labels[order]))}
    results = HERE.parent / "bench" / "results.json"
    if results.exists():
        data["bench"] = json.loads(results.read_text())
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")).replace("NaN", "null"))
    shutil.copy(HERE / "index.html", out)
    shutil.copy(HERE / "app.js", out)
    subprocess.run([sys.executable, "-m", "ziglang", "c++", "-target", "wasm32-wasi", "-O3", "-std=c++17",
                    "-msimd128", "-fno-exceptions", "-mexec-model=reactor", "-s",
                    "-o", str(out / "nearfield.wasm"), str(HERE / "wasm.cpp")], check=True)
    print("built", out, f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "site"))
