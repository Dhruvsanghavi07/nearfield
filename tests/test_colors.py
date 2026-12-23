import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
from colors import ID, NAMES, shares


def product(fill, background="white"):
    im = Image.new("RGB", (224, 224), background)
    ImageDraw.Draw(im).ellipse((50, 60, 180, 190), fill=fill)
    return im


@pytest.mark.parametrize("fill, want", [
    ((22, 22, 24), "black"), ((48, 45, 44), "black"), ((128, 128, 130), "grey"), ((190, 25, 35), "red"), ((95, 15, 25), "red"),
    ((235, 120, 30), "orange"), ((240, 205, 50), "yellow"), ((40, 120, 60), "green"), ((24, 48, 38), "green"), ((30, 60, 160), "blue"), ((28, 36, 78), "blue"),
    ((110, 50, 150), "purple"), ((240, 130, 180), "pink"), ((245, 190, 200), "pink"), ((120, 72, 40), "brown"), ((165, 105, 60), "brown"),
    ((75, 48, 32), "brown"), ((222, 205, 175), "beige"),
])
def test_names_plain_products(fill, want):
    p = shares(product(fill))
    assert NAMES[p.argmax()] == want, dict(zip(NAMES, p.round(2)))


def test_white_product_and_background():
    assert NAMES[shares(product((252, 252, 252))).argmax()] == "white"
    assert shares(product((22, 22, 24)))[ID["white"]] < 0.1, "the background is not part of the product"


def test_two_colors_share():
    im = product((20, 20, 20))
    ImageDraw.Draw(im).rectangle((50, 125, 180, 190), fill=(190, 25, 35))
    p = shares(im)
    assert p[ID["black"]] > 0.25 and p[ID["red"]] > 0.25
