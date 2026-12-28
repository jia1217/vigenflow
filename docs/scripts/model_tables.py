#!/usr/bin/env python3
"""Write the model tables in docs/models.md and docs/zh/models.md from docs/data/models.json.

  model_tables.py           update both pages
  model_tables.py --check   change nothing; fail if a page or README.md differs from the data

docs/data/models.zh.json has the Chinese words for the tables.
"""
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
MODELS = json.loads((DOCS / "data/models.json").read_text(encoding="utf-8"))
ZH = json.loads((DOCS / "data/models.zh.json").read_text(encoding="utf-8"))


def english(text):
    return text


def chinese(text):
    if text in ZH:
        return ZH[text]
    if re.fullmatch(r"[\d.]+ s", text):
        return text[:-1] + "秒"
    if re.search(r"[a-z]{2,}", text):  # sizes such as "8.6 GB" and "16 GB + LoRA" stay as they are
        sys.exit(f"docs/data/models.zh.json has no Chinese for: {text}")
    return text


def link(m, prefix, t=english):
    anchor = f"#{m['anchor']}" if "anchor" in m else ""
    note = (" " if t is english else "") + t(m["note"]) if "note" in m else ""
    return f"**[{m['name']}]({prefix}examples/{m['page']}.md{anchor})**{note}"


def table(header, align, rows):
    lines = [header, align] + [[*r] for r in rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def site_table(group, prefix, t):
    rows = MODELS[group]
    first = {"image": [], "edit": [("Input images", "---:", "inputs")], "video": [("Tasks", "---", "tasks")]}[group]
    size = [] if group == "edit" else [("Download", "---:", "weights")]
    cols = first + size + [("Steps", "---:", "steps"), ("Time", "---:", "time")]
    return table(
        [t("Model and ID"), *(t(c[0]) for c in cols), t("Name for `--only`")],
        ["---", *(c[1] for c in cols), "---"],
        ([f"{link(m, prefix, t)}<br>`{m['id']}`", *(t(m[c[2]]) for c in cols), f"`{m['only']}`"] for m in rows),
    )


def readme_rows(group):
    keys = {"image": ["weights"], "edit": ["inputs"], "video": ["tasks", "weights"]}[group] + ["steps", "time"]
    for m in MODELS[group]:
        ok = f"✅ ({m['since']})" if "since" in m else "✅"
        yield "| " + " | ".join([link(m, "docs/"), f"`{m['id']}`", *(m[k] for k in keys), ok, ok]) + " |"


def update(name, prefix, t, check):
    page = DOCS / name
    old = new = page.read_text(encoding="utf-8")
    for group in MODELS:
        pattern = rf"(<!-- models:{group} -->\n)(?:.*?)(\n?<!-- /models:{group} -->)"
        rows = site_table(group, prefix, t)
        new, n = re.subn(pattern, lambda m: m[1] + "\n" + rows + "\n\n" + m[2].lstrip("\n"), new, flags=re.S)
        if n != 1:
            sys.exit(f"docs/{name}: expected one models:{group} block, found {n}")
    if not check:
        page.write_text(new, encoding="utf-8")
    elif new != old:
        return [f"docs/{name} is out of date: run docs/scripts/model_tables.py"]
    return []


def main():
    check = "--check" in sys.argv[1:]
    problems = update("models.md", "", english, check) + update("zh/models.md", "../", chinese, check)
    if not check:
        return
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8").splitlines()
    problems += [f"README.md has no row like: {r}" for g in MODELS for r in readme_rows(g) if r not in readme]
    if problems:
        sys.exit("\n".join(problems))
    print("Model tables match docs/data/models.json")


if __name__ == "__main__":
    main()
