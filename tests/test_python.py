import nearfield
import numpy as np
import pytest


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(30, 32)) * 3
    x = centers[rng.integers(30, size=5000)] + rng.normal(size=(5000, 32))
    q = centers[rng.integers(30, size=100)] + rng.normal(size=(100, 32))
    return x.astype("f4"), q.astype("f4")


def recall(got, want):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(got, want)])


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_exact_matches_numpy(data, metric):
    x, q = data
    ix = nearfield.Index(32, metric=metric)
    ix.add(x)
    if metric == "cosine":
        d = 1 - (q / np.linalg.norm(q, axis=1)[:, None]) @ (x / np.linalg.norm(x, axis=1)[:, None]).T
    else:
        d = ((q[:, None] - x[None]) ** 2).sum(-1)
    labels, dist = ix.exact(q, k=10)
    assert np.array_equal(labels, np.argsort(d, axis=1)[:, :10])
    assert np.allclose(dist, np.sort(d, axis=1)[:, :10], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("storage", ["f32", "u8"])
def test_recall_against_float_truth(data, storage):
    x, q = data
    truth = np.argsort(((q[:, None] - x[None]) ** 2).sum(-1), axis=1)[:, :10]
    ix = nearfield.Index(32, storage=storage)
    ix.add(x)
    assert recall(ix.search(q, k=10, ef=100)[0], truth) > 0.95


def test_recall_rises_with_ef(data):
    x, q = data
    ix = nearfield.Index(32, M=6, ef_construction=40)
    ix.add(x)
    truth = ix.exact(q)[0]
    r = [recall(ix.search(q, ef=ef)[0], truth) for ef in (10, 40, 200)]
    assert r[0] <= r[1] <= r[2] and r[2] > 0.95


def test_labels_remove_save_load(data, tmp_path):
    x, q = data
    ix = nearfield.Index(32)
    ix.add(x, labels=np.arange(5000) + 10_000)
    first = int(ix.search(q[:1], k=1)[0][0, 0])
    assert first >= 10_000 and ix.remove(first) and len(ix) == 4999
    keep = int(ix.search(q[:1], k=1)[0][0, 0])
    assert np.array_equal(ix.get(keep), x[keep - 10_000])
    with pytest.raises(RuntimeError):
        ix.get(first)
    ix.save(str(tmp_path / "a.nf"))
    back = nearfield.Index.load(str(tmp_path / "a.nf"))
    assert len(back) == 4999
    assert first not in back.search(q[:1], k=50, ef=100)[0]
    assert np.array_equal(back.search(q)[0], ix.search(q)[0])


def test_rejects_bad_input(data, tmp_path):
    x, _ = data
    ix = nearfield.Index(32)
    with pytest.raises(ValueError):
        ix.add(x[:, :8])
    with pytest.raises(ValueError):
        nearfield.Index(32, metric="dot")
    with pytest.raises(RuntimeError):
        ix.add(np.full((1, 32), np.nan))
    (tmp_path / "junk").write_bytes(b"x" * 500)
    with pytest.raises(RuntimeError, match="corrupt"):
        nearfield.Index.load(str(tmp_path / "junk"))
    ix.add(x[:3])
    assert ix.search(x[:1], k=5)[0].tolist()[0][3:] == [-1, -1]
