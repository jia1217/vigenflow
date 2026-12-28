#!/usr/bin/env python3
"""Write the model tables in docs/models.md from docs/data/models.json.

  model_tables.py           update docs/models.md
  model_tables.py --check   change nothing; fail if docs/models.md or README.md differs from the data
"""
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
MODELS = json.loads((DOCS / "data/models.json").read_text(encoding="utf-8"))


def link(m, prefix):
    anchor = f"#{m['anchor']}" if "anchor" in m else ""
    note = f" {m['note']}" if "note" in m else ""
    return f"**[{m['name']}]({prefix}examples/{m['page']}.md{anchor})**{note}"


def table(header, align, rows):
    lines = [header, align] + [[*r] for r in rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def site_table(group):
    rows = MODELS[group]
    first = {"image": [], "edit": [("Input images", "---:", "inputs")], "video": [("Tasks", "---", "tasks")]}[group]
    size = [] if group == "edit" else [("Download", "---:", "weights")]
    cols = first + size + [("Steps", "---:", "steps"), ("Time", "---:", "time")]
    return table(
        ["Model and ID", *(c[0] for c in cols), "Name for `--only`"],
        ["---", *(c[1] for c in cols), "---"],
        ([f"{link(m, '')}<br>`{m['id']}`", *(m[c[2]] for c in cols), f"`{m['only']}`"] for m in rows),
    )


def readme_rows(group):
    keys = {"image": ["weights"], "edit": ["inputs"], "video": ["tasks", "weights"]}[group] + ["steps", "time"]
    for m in MODELS[group]:
        ok = f"✅ ({m['since']})" if "since" in m else "✅"
        yield "| " + " | ".join([link(m, "docs/"), f"`{m['id']}`", *(m[k] for k in keys), ok, ok]) + " |"


def main():
    check = "--check" in sys.argv[1:]
    page = DOCS / "models.md"
    old = new = page.read_text(encoding="utf-8")
    for group in MODELS:
        pattern = rf"(<!-- models:{group} -->\n)(?:.*?)(\n?<!-- /models:{group} -->)"
        new, n = re.subn(pattern, lambda m: m[1] + "\n" + site_table(group) + "\n\n" + m[2].lstrip("\n"), new, flags=re.S)
        if n != 1:
            sys.exit(f"docs/models.md: expected one models:{group} block, found {n}")
    if not check:
        page.write_text(new, encoding="utf-8")
        return
    problems = [] if new == old else ["docs/models.md is out of date: run docs/scripts/model_tables.py"]
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8").splitlines()
    problems += [f"README.md has no row like: {r}" for g in MODELS for r in readme_rows(g) if r not in readme]
    if problems:
        sys.exit("\n".join(problems))
    print("Model tables match docs/data/models.json")


if __name__ == "__main__":
    main()
