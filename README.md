# Nearfield

**A vector search engine in C++: an HNSW index with SIMD kernels and 8-bit storage, usable from Python and in the browser through WebAssembly.**

[![CI](https://github.com/Dhruvsanghavi07/nearfield/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhruvsanghavi07/nearfield/actions/workflows/ci.yml)

**Live demo: https://dhruvsanghavi07.github.io/nearfield/** · pick a clothing photo and find the most similar items among 60,000. The engine runs inside the page; there is no server.

Vector search is the retrieval step behind RAG, recommendations and image search. Comparing a query with every vector is exact but slow. Nearfield links each vector to a few neighbours and walks that graph towards the query, so it measures a small share of the data and still finds nearly all of the true nearest neighbours.

## Benchmarks

Searches per second at 95% recall@10, on one CPU thread. Every engine uses the same graph settings (M = 16, ef_construction = 200, k = 10) and the same 1,000 held-out queries.

| Engine | 60,000 photos, 784-d | Build | 513,157 word embeddings, 300-d | Build |
|---|---|---|---|---|
| **Nearfield, 8-bit** | 21,774 | 8 s | 4,366 | 112 s |
| FAISS, 8-bit | 10,722 | 16 s | 3,819 | 178 s |
| **Nearfield, full precision** | 14,476 | 12 s | 4,752 | 125 s |
| FAISS, full precision | 15,779 | 13 s | 4,236 | 156 s |
| hnswlib, full precision | 11,751 | 13 s | 4,475 | 140 s |

- **Memory:** on the word embeddings, the 8-bit index takes 247 MB and full precision takes 707 MB.
- **Accuracy limit:** on the word embeddings, the 8-bit index reaches at most 0.977 recall at the highest effort tested, against 0.988 in full precision.
- **How far to trust these numbers:** they come from a shared 2-core cloud machine (Intel Xeon 2.1 GHz, AVX-512), where repeat runs varied by up to about 25%. Treat gaps smaller than that as ties. The two 8-bit engines were measured in the same run; the full-precision engines were measured in an earlier one.
- **FAISS's 8-bit mode** gets vectors zero-padded to a multiple of 16 dimensions, because it was about 3.5 times slower to build without that.

All recall and speed points are in [`bench/results.json`](bench/results.json). The script is [`bench/run.py`](bench/run.py).

## Use it

```bash
pip install git+https://github.com/Dhruvsanghavi07/nearfield
```

```python
import numpy as np, nearfield

x = np.random.rand(100_000, 128).astype("f4")
index = nearfield.Index(dim=128, metric="cosine", storage="u8")
index.add(x)                                    # uses all cores
labels, distances = index.search(x[:5], k=10, ef=64)
index.save("vectors.nf")
index = nearfield.Index.load("vectors.nf")
```

In C++, include `include/nearfield.hpp`. It has no dependencies.

| Setting | Effect |
|---|---|
| `metric` | `l2` (squared Euclidean) or `cosine` |
| `storage` | `f32`, or `u8` for one byte per dimension |
| `M` | links per vector: more memory, higher recall |
| `ef_construction` | build effort |
| `ef` | search effort: slower and more accurate |

## How it works

- **Graph.** HNSW ([Malkov and Yashunin, 2016](https://arxiv.org/abs/1603.09320)): a search takes long hops through sparse upper levels, then runs a beam search on the bottom level, which holds every vector.
- **Concurrent build.** Threads insert at the same time with one small lock per node, and never hold two locks. A node's own links are written before anything links to it, so no thread can reach a half-built node. ThreadSanitizer checks this in CI.
- **SIMD chosen at run time.** AVX-512, AVX2, NEON and WebAssembly kernels, with a scalar fallback. One x86 binary picks the best one for its CPU.
- **8-bit storage.** Vectors are scaled to bytes over a range sampled from the data, clipping the most extreme 0.1% at each end. Data that is already bytes, such as pixels, is stored without loss.
- **Safe files.** Saved indexes carry a checksum, and every link is bounds-checked on load, so a damaged file gives an error instead of a crash.

## Limitations

- In full precision it is about level with FAISS, not ahead of it.
- Removed vectors are skipped in results but keep their memory until the index is rebuilt.
- No filtered search and no on-disk index: everything lives in memory.
- Searches can run in parallel, but not while vectors are being added.
- Reordering nodes for cache locality (`reorder()`) gave no clear speedup in these benchmarks. The demo uses it to group similar photos into the same image file.
- The demo compares pixels, so "similar" means shape and shade, not brand or style. It times repeated runs of one query, which flatters both methods because the data is already in cache.

## Develop

```bash
g++ -std=c++17 -O3 -pthread tests/test_core.cpp -o test_core && ./test_core
pip install ".[dev]" && pytest -q tests
pip install ".[bench]" && python bench/run.py fashion words --json bench/results.json   # about 25 minutes, 600 MB download
pip install ziglang pillow && python web/build.py site && python -m http.server -d site
```

## Credits

Built by Dhruv Sanghavi with AI assistance (Claude). MIT licence. Data: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research, MIT) and the vectors from spaCy's [en_core_web_lg](https://github.com/explosion/spacy-models/releases/tag/en_core_web_lg-3.7.1), downloaded at run time and not included here.
