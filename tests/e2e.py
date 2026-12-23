"""Opens the built demo in Chromium and holds a conversation with it, including the real language model.

    python tests/e2e.py site
"""
import functools
import http.server
import sys
import threading

from playwright.sync_api import sync_playwright


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=sys.argv[1]))
threading.Thread(target=server.serve_forever, daemon=True).start()

with sync_playwright() as p:
    page = p.chromium.launch().new_page(viewport={"width": 1300, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    page.wait_for_selector(".item", timeout=60_000)

    def ask(text, title, words, at_least=6):
        """Sends a message, then checks the heading and how many of the first 12 names contain an expected word."""
        page.fill("#say", text)
        page.click("#send")
        page.wait_for_function("!document.getElementById('send').disabled", timeout=240_000)
        got, names = page.inner_text("#title"), page.locator(".name").all_inner_texts()[:12]
        good = sum(any(w in n.lower() for w in words) for n in names)
        print(f"\n{text!r} -> {got!r}  [{good} of {len(names)} names match]\n  {page.inner_text('#stats')}")
        print(f"  assistant: {page.locator('.bot').last.inner_text()}")
        for n in names[:5]:
            print("   -", n)
        assert title in got.lower(), f"heading was {got!r}"
        assert good >= at_least, f"only {good} of {len(names)} names contain {words}"

    ask("show me blue sofas", "blue sofas", ["sofa", "couch", "loveseat", "sectional"])
    ask("in green", "green sofas", ["sofa", "couch", "loveseat", "sectional"])
    ask("more like the first one", "like:", ["sofa", "couch", "loveseat", "sectional"])
    ask("black boots", "black boots", ["boot"])
    ask("not leather", "no leather", ["boot"])
    assert not any("leather" in n.lower() for n in page.locator(".name").all_inner_texts())
    ask("ottomans", "ottomans", ["ottoman", "pouf", "stool", "bench"])
    ask("red running shoes", "red running shoes", ["shoe", "sneaker", "running", "trainer"], 4)
    ask("a ring with a big blue stone", "blue", ["ring"], 8)
    ask("floral rug", "floral rug", ["rug", "floral"], 8)
    ask("a blag bag", "black bag", ["bag", "tote", "backpack", "clutch", "satchel", "purse"], 8)  # a typo a real user made
    assert 'I read "blag" as "black"' in page.locator(".bot").last.inner_text()
    ask("black handbags", "black handbags", ["black"], 10)
    ask("white sneakers", "white sneakers", ["white"], 9)
    # Things the catalogue lacks must be refused, with the previous results left alone.
    for text in ("a black sunglasses", "trampoline", "watches"):
        before = page.inner_text("#title")
        page.fill("#say", text)
        page.click("#send")
        page.wait_for_function("!document.getElementById('send').disabled")
        reply = page.locator(".bot").last.inner_text()
        print(f"\n{text!r} -> {reply}")
        assert "has no" in reply and page.inner_text("#title") == before
    page.locator(".item").nth(3).click()
    page.wait_for_function("document.getElementById('title').textContent.startsWith('Like:')")
    broken = page.evaluate("""async () => { await new Promise(r => setTimeout(r, 1500));
      return [...document.querySelectorAll('.item img')].filter(i => i.complete && !i.naturalWidth).length; }""")
    assert broken == 0 and not errors, (broken, errors)
    print("\nend-to-end test passed")
