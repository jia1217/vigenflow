#!/usr/bin/env python3
"""Check every internal link, #anchor, image and video in the built site."""
import os
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve()
base = os.environ.get("DOCS_BASE", "/")


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.refs = set(), []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if attrs.get(key):
                self.refs.append(attrs[key])


pages = {p: Page(p) for p in root.rglob("*.html")}
errors, count = [], 0
for path, page in pages.items():
    if path.name == "404.html":
        continue
    for ref in page.refs:
        url = urlsplit(ref)
        if url.scheme or url.netloc:
            continue
        count += 1
        name = path.relative_to(root)
        if url.path.startswith("/"):
            if not url.path.startswith(base):
                errors.append(f"{name}: {ref} is outside {base}")
                continue
            target = root / unquote(url.path[len(base):])
        else:
            target = path.parent / unquote(url.path) if url.path else path
        target = target.resolve()
        if target.is_dir():
            target /= "index.html"
        if not target.exists() and target.with_name(target.name + ".html").exists():
            target = target.with_name(target.name + ".html")
        if not target.exists():
            errors.append(f"{name}: {ref} does not exist")
        elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
            errors.append(f"{name}: {ref} has no such heading")

print(f"Checked {count} links and files on {len(pages)} pages: {len(errors)} problems")
sys.exit("\n".join(sorted(set(errors))) if errors else 0)
