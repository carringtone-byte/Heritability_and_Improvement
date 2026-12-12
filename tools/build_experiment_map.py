"""Build and validate the offline, dependency-free RSI experiment map."""
import argparse
import base64
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = DOCS / "experiments.json"
TEMPLATE = DOCS / "index.template.html"
PAGE = DOCS / "index.html"
TOKEN = "__RSI_EXPERIMENT_DATA__"
ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
KINDS = {"scoping", "positive", "mixed", "negative", "incomplete"}
REQUIRED = {"id", "title", "lane", "parents", "kind", "question", "positive", "negative", "scope", "refs"}


def read(path):
    return path.read_text(encoding="utf-8-sig")


def anchor_keys(path):
    counts = {}
    keys = set()
    for heading in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*#*\s*$", read(path)):
        heading = heading.replace(chr(96), "").lower()
        slug = re.sub(r"[^\w -]", "", heading).replace(" ", "-")
        n = counts.get(slug, 0)
        counts[slug] = n + 1
        keys.add(f"{slug}-{n}" if n else slug)
    return keys


def validate(data):
    lanes = data["lanes"]
    nodes = data["nodes"]
    assert len(lanes) == 5 and lanes[0]["id"] == "scope", "expected scope plus the four tracks"
    lane_ids = {l["id"] for l in lanes}
    assert len(lane_ids) == len(lanes)
    assert all(l.get("title") and l.get("description") for l in lanes)
    assert len(nodes) >= 35, "accidental truncation: expected at least 35 distinct studies"
    assert len({n["id"] for n in nodes}) == len(nodes), "duplicate node ID"
    assert {n["lane"] for n in nodes} == lane_ids, "every track needs nodes"
    known = set()
    titles = set()
    roots = []
    for n in nodes:
        assert REQUIRED <= n.keys(), (n.get("id"), "missing fields", REQUIRED - n.keys())
        key = n["id"]
        assert ID.fullmatch(key), key
        assert n["kind"] in KINDS and n["lane"] in lane_ids, key
        assert all(isinstance(n[k], str) and n[k].strip() for k in (
            "title", "question", "positive", "negative", "scope")), key
        assert n["title"] not in titles, (key, "duplicate title")
        titles.add(n["title"])
        assert isinstance(n["parents"], list), key
        assert len(n["parents"]) == len(set(n["parents"])), (key, "duplicate parent")
        assert set(n["parents"]) <= known, (key, "forward, missing or cyclic parent")
        if not n["parents"]:
            roots.append(key)
        assert n["refs"], (key, "no evidence link")
        for ref in n["refs"]:
            assert ref["label"].strip(), key
            u = urlsplit(ref["path"])
            assert not (u.scheme or u.netloc or u.query), key
            target = (ROOT / unquote(u.path)).resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), (key, str(target))
            if u.fragment and target.suffix.lower() == ".md":
                assert unquote(u.fragment) in anchor_keys(target), (key, ref)
        known.add(key)
    assert len(roots) == 1 and nodes[0]["lane"] == "scope", roots
    assert [p["id"] for p in data["programs"]] == ["jancsi", "sol"]
    top = [n for n in nodes if roots[0] in n["parents"]]
    assert [n["id"] for n in top] == ["jancsi", "sol"] and all(
        n["parents"] == roots for n in top), "the first split must contain exactly the two named programs"
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        if n["lane"] == "scope":
            continue
        assert n["program"] in {"jancsi", "sol"}
        assert n["lane"] in next(p["lanes"] for p in data["programs"] if p["id"] == n["program"])
        assert all(by_id[x]["program"] == n["program"] for x in n["parents"]), n["id"]
    assert all("C:\\" not in n[k] and "\ufffd" not in n[k] for n in nodes
               for k in ("title", "question", "positive", "negative", "scope"))


def build(check=False):
    data = json.loads(read(DATA))
    validate(data)
    template = read(TEMPLATE)
    assert template.count(TOKEN) == 1, "missing or duplicated JSON placeholder"
    # Escape HTML script delimiters even when a future dataset contains literal tags.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    mark_token = "__RSI_RESEARCH_MARK__"
    assert template.count(mark_token) == 1, "missing or duplicated logo placeholder"
    mark = base64.b64encode((DOCS / "assets/research-mark.png").read_bytes()).decode("ascii")
    html = template.replace(TOKEN, payload).replace(mark_token, "data:image/png;base64," + mark)
    if check:
        assert PAGE.is_file() and read(PAGE) == html, "generated page is stale; rebuild it"
    else:
        PAGE.write_text(html, encoding="utf-8", newline="\n")
    print(f"Verified {len(data['nodes'])} nodes, {sum(len(n['parents']) for n in data['nodes'])} "
          f"research links and {sum(len(n['refs']) for n in data['nodes'])} local source references.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="validate the dataset and detect stale generated HTML")
    build(p.parse_args().check)
