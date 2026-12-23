"""Builds the demo site: a searchable catalogue of real product photos.

    pip install . -r web/requirements.txt && python web/build.py site

1. Picks products from Amazon Berkeley Objects (CC BY 4.0) and downloads their photos.
2. Embeds every photo with CLIP ViT-B/32, an image-text model.
3. Builds a nearfield index, measures it, and compiles the engine to WebAssembly.
Downloads and embeddings are cached, so a rebuild takes a few minutes less.
"""
import argparse
import csv
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nearfield
import numpy as np
from colors import NAMES, shares
from PIL import Image

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "nearfield-demo"
ABO = "https://amazon-berkeley-objects.s3.amazonaws.com/"
MODEL = "Xenova/clip-vit-base-patch32"

TYPES = {
    "shoes": ["SHOES"], "boots": ["BOOT", "BOOTS"], "sandals": ["SANDAL", "SANDALS"], "hats": ["HAT"],
    "handbags": ["HANDBAG"], "backpacks": ["BACKPACK"], "wallets": ["WALLET"], "luggage": ["LUGGAGE", "SUITCASE"],
    "rings": ["FINERING", "RING"], "necklaces": ["FINENECKLACEBRACELETANKLET", "NECKLACE", "BRACELET"],
    "earrings": ["FINEEARRING", "EARRING"], "watches": ["WATCH"], "sofas": ["SOFA"], "chairs": ["CHAIR"],
    "stools": ["STOOL_SEATING"], "ottomans": ["OTTOMAN"], "benches": ["BENCH"], "tables": ["TABLE"], "desks": ["DESK"],
    "beds": ["BED", "BED_FRAME", "HEADBOARD"], "dressers": ["DRESSER"], "cabinets": ["CABINET"],
    "shelves": ["SHELF"], "lamps": ["LAMP", "LIGHT_FIXTURE"], "mirrors": ["HOME_MIRROR"], "rugs": ["RUG"],
    "pillows": ["PILLOW"], "vases": ["VASE"], "planters": ["PLANTER"], "wall art": ["WALL_ART"], "clocks": ["CLOCK"],
    "mugs": ["DRINKING_CUP"],
}
CATEGORY = {t: c for c, ts in TYPES.items() for t in ts}
CAP = 2500  # per category, so no single one dominates
MIN = 20    # smaller categories are dropped


def get(url, path=None, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if path:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(path)
            return data
        except Exception:
            if i == tries - 1:
                raise


def english(values):
    for v in values or []:
        if v.get("language_tag", "").startswith("en"):
            return v
    return None


def listings():
    tar = CACHE / "abo-listings.tar"
    if not tar.exists():
        get(ABO + "archives/abo-listings.tar", tar)
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            if m.name.endswith(".json.gz"):
                for line in gzip.decompress(t.extractfile(m).read()).splitlines():
                    yield json.loads(line)


def choose():
    paths = {}
    table = gzip.decompress(get(ABO + "images/metadata/images.csv.gz")).decode()
    for row in csv.DictReader(io.StringIO(table)):
        paths[row["image_id"]] = row["path"]
    groups, seen_image, seen_name, types = defaultdict(list), set(), set(), Counter()
    for p in listings():
        kind = (p.get("product_type") or [{}])[0].get("value", "")
        types[kind] += 1
        name, image = english(p.get("item_name")), p.get("main_image_id")
        if kind not in CATEGORY or not name or image not in paths:
            continue
        title = re.sub(r"\s+", " ", name["value"]).strip()
        title = re.sub(r"^(\[?find\.?\]?\s+)?Amazon Brand\s*[-–:]*\s*", "", title)
        if "swatch" in title.lower():  # fabric samples listed as furniture
            continue
        color = english(p.get("color")) or {}
        # The same product is listed once per size; keep one photo per name without its size.
        key = re.sub(r"[\d.]+", "", title.lower())
        if image in seen_image or key in seen_name or len(title) < 8:
            continue
        seen_image.add(image)
        seen_name.add(key)
        label = " ".join(dict.fromkeys([color.get("value", ""), *color.get("standardized_values", [])])).strip()
        groups[CATEGORY[kind]].append({"n": title[:140], "c": CATEGORY[kind], "k": label[:60], "path": paths[image]})
    print("most common types:", types.most_common(60))
    rng = np.random.default_rng(0)
    out = []
    for c in TYPES:
        g = groups[c]
        if len(g) < MIN:
            print(f"  dropped {c}: only {len(g)}")
            continue
        out += [g[i] for i in sorted(rng.permutation(len(g))[:CAP])]
        print(f"  {c}: {min(len(g), CAP)} of {len(g)}")
    return out


def photo(item):
    """Loads a product photo padded to a square, so CLIP and the page both see all of it."""
    path = CACHE / "photos" / item["path"].replace("/", "_")
    if not path.exists():
        get(ABO + "images/small/" + item["path"], path)
    im = Image.open(path).convert("RGB")
    side = max(im.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return square


class Clip:
    """The same ONNX files the browser uses for text, so both sides produce the same vectors."""

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
        self.tok.encode("a photo")  # fail here, not after ten minutes of embedding, if the library changes
        self.vision = ort.InferenceSession(hf_hub_download(MODEL, "onnx/vision_model.onnx"))
        self.words = ort.InferenceSession(hf_hub_download(MODEL, "onnx/text_model_quantized.onnx"))

    def images(self, batch):
        x = np.stack([np.asarray(im.resize((224, 224), Image.BICUBIC), "f4") / 255 for im in batch])
        x = (x - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        return self.unit(self.vision.run(["image_embeds"], {"pixel_values": x.transpose(0, 3, 1, 2).astype("f4")})[0])

    def text(self, phrases):
        out = [self.words.run(["text_embeds"], {"input_ids": np.array([self.tok.encode(p).ids], "i8")})[0][0]
               for p in phrases]
        return self.unit(np.array(out))

    @staticmethod
    def unit(v):
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("f4")


def embed(items, clip):
    cached = CACHE / "embeddings.npz"
    known = {}
    if cached.exists():
        with np.load(cached) as z:
            known = dict(zip(z["paths"].tolist(), z["vectors"]))
    todo = [it for it in items if it["path"] not in known]
    with ThreadPoolExecutor(16) as pool:
        for i in range(0, len(todo), 32):
            part = todo[i:i + 32]
            for it, v in zip(part, clip.images(list(pool.map(photo, part)))):
                known[it["path"]] = v
            if i % 1600 == 0:
                print(f"  embedded {i + len(part):,} of {len(todo):,}", flush=True)
    x = np.array([known[it["path"]] for it in items], "f4")
    np.savez(cached, paths=np.array([it["path"] for it in items]), vectors=x)
    return x


def phrases():
    """Every plain color + category phrase, worded by the page's own code."""
    js = f"""import {{ CATEGORIES, COLORS, emptyState, phrase }} from {json.dumps((HERE / "chat.js").as_uri())};
    const out = [];
    for (const c of [null, ...Object.keys(CATEGORIES)]) for (const k of [[], ...Object.keys(COLORS).map(x => [x])])
      if (c || k.length) out.push([phrase({{ ...emptyState(), category: c, colors: k }}), c, k[0] ?? null]);
    console.log(JSON.stringify(out));"""
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", js], check=True, capture_output=True).stdout)


def evaluate(items, x, texts, vectors, index):
    """Two questions: does the index agree with an exact scan, and do text searches find the right things?"""
    exact = np.argsort(-(vectors @ x.T), axis=1)[:, :24]
    cats = np.array([it["c"] for it in items])
    report = {"products": len(items), "text_searches": len(texts)}
    for ef in (24, 64, 128, 256, 512):
        got = index.search(vectors, k=24, ef=ef)[0]
        report[f"text_recall_ef{ef}"] = float(np.mean([len(set(a) & set(b)) / 24 for a, b in zip(got, exact)]))
    pick = np.random.default_rng(1).choice(len(x), min(500, len(x)), replace=False)
    want = np.argsort(-(x[pick] @ x.T), axis=1)[:, :24]
    got = index.search(x[pick], k=24, ef=128)[0]
    report["photo_recall_ef128"] = float(np.mean([len(set(a) & set(b)) / 24 for a, b in zip(got, want)]))
    present = set(cats)
    plain = [i for i, (_, c, k) in enumerate(texts) if c in present and k is None]
    report["category_precision_at_12"] = float(np.mean([(cats[exact[i][:12]] == texts[i][1]).mean() for i in plain]))
    report["category_precision_by_chance"] = float(np.mean([(cats == texts[i][1]).mean() for i in plain]))
    worst = sorted(((cats[exact[i][:12]] == texts[i][1]).mean(), texts[i][1]) for i in plain)[:6]
    print(json.dumps(report, indent=1), "\nhardest categories:", worst)
    return report


def build_index(x):
    index = nearfield.Index(x.shape[1], metric="cosine", storage="u8", M=12)
    index.add(x)
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="site", type=Path)
    out = ap.parse_args().out
    shutil.rmtree(out, ignore_errors=True)
    (out / "p").mkdir(parents=True)
    (CACHE / "photos").mkdir(parents=True, exist_ok=True)
    items, clip = choose(), Clip()
    print(f"{len(items):,} products")
    texts = phrases()
    vectors = clip.text([t for t, _, _ in texts])
    x = embed(items, clip)

    # Near-identical photos (the same item in another listing) make dull results: keep the first of each.
    probe = nearfield.Index(x.shape[1], metric="cosine")
    probe.add(x)
    near, dist = probe.search(x, k=6, ef=64)
    drop = {int(j) for i in range(len(x)) for j, d in zip(near[i], dist[i]) if j > i and d < 0.012}
    keep = [i for i in range(len(x)) if i not in drop]
    items, x = [items[i] for i in keep], x[keep]
    print(f"{len(items):,} left after removing near-duplicates")

    # CLIP puts photos and text in separate regions, with a few extreme dimensions that 8-bit storage
    # would clip. Centring each kind on its own mean removes both problems.
    before = evaluate(items, x, texts, vectors, build_index(x))
    text_mean = vectors.mean(0)
    x, vectors = Clip.unit(x - x.mean(0)), Clip.unit(vectors - text_mean)
    index = build_index(x)
    index.save(str(out / "index.bin"))
    report = {**evaluate(items, x, texts, vectors, index), "before_centring": before}

    def save(i):
        im = photo(items[i])
        im.resize((224, 224), Image.LANCZOS).save(out / "p" / f"{i}.webp", quality=78, method=4)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, range(len(items))))

    def seen(i):
        p = shares(photo(items[i]))
        top = [c for c in np.argsort(-p)[:4] if p[c] >= 0.05]
        return [int(v) for c in top for v in (c, round(100 * p[c]))]
    with ThreadPoolExecutor(4) as pool:
        photo_colors = list(pool.map(seen, range(len(items))))

    cats = sorted({it["c"] for it in items})
    (out / "catalog.json").write_text(json.dumps({
        "dim": x.shape[1], "categories": cats, "colors": NAMES, "report": report,
        "items": [[it["n"], cats.index(it["c"]), it["k"], p] for it, p in zip(items, photo_colors)],
        "phrases": [t for t, _, _ in texts], "textMean": [round(float(v), 6) for v in text_mean]}, separators=(",", ":"), ensure_ascii=False))
    np.round(vectors * 127 / np.abs(vectors).max(1, keepdims=True)).astype("i1").tofile(out / "phrases.bin")
    # Color check. CLIP judges each result's color on its own, as a second opinion that the ranking never sees.
    judge = Clip.unit(clip.text([f"a photo of a {n} product" for n in NAMES]) - text_mean)
    sim = x @ judge.T
    order = np.argsort(-(vectors @ x.T), axis=1).astype("i4")
    np.concatenate([(sim - sim.mean(0)).argmax(1).astype("i4"), order.ravel()]).tofile(out / "check.bin")
    subprocess.run(["node", str(HERE / "check_colors.mjs"), str(out)], check=True)
    (out / "check.bin").unlink()
    results = HERE.parent / "bench" / "results.json"
    shutil.copy(results, out / "bench.json")
    for f in ("index.html", "app.js", "chat.js"):
        shutil.copy(HERE / f, out)
    subprocess.run([sys.executable, "-m", "ziglang", "c++", "-target", "wasm32-wasi", "-O3", "-std=c++17",
                    "-msimd128", "-fno-exceptions", "-mexec-model=reactor", "-s",
                    "-o", str(out / "nearfield.wasm"), str(HERE / "wasm.cpp")], check=True)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    first = sum((out / f).stat().st_size for f in ("index.bin", "catalog.json", "phrases.bin", "nearfield.wasm")) / 1e6
    print(f"built {out}: {size:.0f} MB, first load {first:.1f} MB")


if __name__ == "__main__":
    main()
