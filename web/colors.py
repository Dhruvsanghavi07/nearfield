"""Names the colors that are actually visible in a product photo, so a wrong label can be caught."""
import numpy as np
from PIL import Image, ImageDraw

NAMES = ["black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "beige"]
ID = {n: i for i, n in enumerate(NAMES)}


def foreground(im):
    """The product itself: everything not reachable from the edge through near-white pixels."""
    a = np.asarray(im, "u1")
    mask = np.zeros((a.shape[0] + 2, a.shape[1] + 2), "u1")
    mask[1:-1, 1:-1] = np.where(a.min(2) >= 236, 0, 255)
    m = Image.fromarray(mask).copy()  # floodfill needs a writable image
    ImageDraw.floodfill(m, (0, 0), 128)
    return np.asarray(m)[1:-1, 1:-1] != 128


def name_pixels(rgb):
    """Maps RGB pixels (n, 3) to indexes into NAMES."""
    c = rgb.astype("f4") / 255
    v, low = c.max(1), c.min(1)
    d = v - low
    s = np.where(v > 0, d / np.maximum(v, 1e-6), 0)
    r, g, b = c.T
    safe = np.maximum(d, 1e-6)
    h = np.where(v == r, ((g - b) / safe) % 6, np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)) * 60
    out = np.full(len(c), ID["red"])
    for start, end, n in ((14, 40, "orange"), (40, 66, "yellow"), (66, 170, "green"), (170, 258, "blue"),
                          (258, 300, "purple"), (300, 345, "pink")):
        out[(h >= start) & (h < end)] = ID[n]
    warm = (h >= 8) & (h < 50)
    out[warm & (v < 0.72) & (s > 0.2)] = ID["brown"]
    out[(h >= 18) & (h < 70) & (s >= 0.08) & (s < 0.42) & (v >= 0.62)] = ID["beige"]
    out[((h >= 335) | (h < 18)) & (s < 0.5) & (s >= 0.12) & (v >= 0.7)] = ID["pink"]
    grey = (s < 0.12) | (d < 0.05)
    out[grey] = ID["grey"]
    out[grey & (v >= 0.84)] = ID["white"]
    out[(v < 0.12) | ((v < 0.32) & (d < 0.07))] = ID["black"]  # hunter green and navy are dark, not black
    return out


def shares(photo, size=96):
    """Share of the product covered by each color, in the order of NAMES."""
    im = photo.convert("RGB").resize((size, size), Image.BILINEAR)
    front = foreground(im)
    px = np.asarray(im)[front]
    if len(px) < 40:  # a white product on a white background leaves almost nothing
        return np.eye(len(NAMES), dtype="f4")[ID["white"]]
    p = np.bincount(name_pixels(px), minlength=len(NAMES)) / len(px)
    pale = p[ID["white"]] + p[ID["grey"]]
    if 0.1 < pale < 0.7:  # soft shadows and highlights around a colored product count for less
        p[ID["white"]] *= 0.4
        p[ID["grey"]] *= 0.6
        p /= p.sum()
    return p.astype("f4")
