"""Phase 6a: map each mention to research organisations with ROR identifiers.

Order of evidence for a mention:
  1. ROR from OpenAlex
  2. manual aliases (data/org_aliases.csv, for names ROR cannot match)
  3. exact match of a comma-separated part of the raw affiliation against ROR names
  4. ROR affiliation API with chosen=true, only when ROR_CLIENT_ID is set (without it: 50 requests/5 min)
A mention with none of these stays unresolved and creates no organisation edge. Email domains are
not used to create edges: an address can be old, and one domain covers many units.

The ROR data dump (CC0) supplies parents and countries. "Top level" walks up from labs to their
university or company, and stops at a university so UC Berkeley and UCLA stay separate.

Output: data/raw/ror/*, data/mention_orgs.parquet, data/organizations.parquet, results/phase_6_orgs.md
"""
import io
import json
import os
import re
import time
import zipfile
from collections import Counter

import pandas as pd
import requests
from unidecode import unidecode

from common import DATA, RAW, RESULTS, load_env, load_json, save_json, write_text_atomic

ROR_DIR = RAW / "ror"
ZENODO = "https://zenodo.org/api/records/6347574/versions/latest"
ROR_API = "https://api.ror.org/v2/organizations"
ALIASES = DATA / "org_aliases.csv"
API_CACHE = ROR_DIR / "api_cache.json"
GENERIC = {"university", "institute", "department", "school", "college", "laboratory", "research", "center", "centre"}


def short_ror(url):
    return url.rsplit("/", 1)[-1] if url else None


def norm(text):
    text = unidecode(text or "").lower().replace("&", " and ")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def fetch_resumable(url, part):
    """Download to a partial file, continuing with Range requests when the connection breaks."""
    for attempt in range(10):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:  # already complete
                    return part.read_bytes()
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                with part.open(mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            return part.read_bytes()
        except requests.RequestException as ex:
            print(f"  {type(ex).__name__}, resuming (attempt {attempt + 1})", flush=True)
            time.sleep(10)
    raise RuntimeError("ROR dump download failed repeatedly")


def download_dump():
    ROR_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(ROR_DIR.glob("*ror-data*.json"))
    if existing:
        return existing[-1]
    record = requests.get(ZENODO, timeout=60).json()
    entry = next(f for f in record["files"] if f["key"].endswith(".zip"))
    print(f"downloading {entry['key']}", flush=True)
    raw = fetch_resumable(entry["links"]["self"], ROR_DIR / "dump.zip.part")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.endswith(".json") and "schema_v2" in n] \
            or [n for n in z.namelist() if n.endswith(".json")]
        name = sorted(names)[-1]
        path = ROR_DIR / name.rsplit("/", 1)[-1]
        path.write_bytes(z.read(name))
    return path


def load_registry(path):
    orgs = {}
    for rec in json.loads(path.read_text(encoding="utf-8")):
        rid = short_ror(rec["id"])
        names = rec.get("names") or []
        display = next((n["value"] for n in names if "ror_display" in n.get("types", [])), None)
        locations = rec.get("locations") or []
        country = locations[0]["geonames_details"].get("country_code") if locations else None
        orgs[rid] = {
            "name": display or (names[0]["value"] if names else rid),
            "labels": [n["value"] for n in names if "acronym" not in n.get("types", [])],
            "types": rec.get("types") or [],
            "country": country,
            "parents": [short_ror(r["id"]) for r in rec.get("relationships") or [] if r.get("type") == "parent"],
        }
    return orgs


def ancestry(rid, orgs):
    """[rid, parent, ..., top level]. Stops at a university, and below a government body."""
    chain = [rid]
    while True:
        org = orgs.get(chain[-1])
        if not org or "education" in org["types"] or not org["parents"]:
            return chain
        parent = org["parents"][0]
        if parent in chain or parent not in orgs or "government" in orgs[parent]["types"]:
            return chain
        chain.append(parent)


def top_level(rid, orgs):
    return ancestry(rid, orgs)[-1]


def organization_rows(used, orgs, known_names, known_countries):
    """One row per organisation in use, plus the parents linking it to its top level."""
    rows = {}
    for rid in used:
        chain = ancestry(rid, orgs)
        for i, node in enumerate(chain):
            org = orgs.get(node)
            rows[node] = {
                "ror": node,
                "name": org["name"] if org else known_names.get(node, node),
                "types": ";".join(org["types"]) if org else "",
                "country": org["country"] if org else known_countries.get(node),
                "part_of": chain[i + 1] if i + 1 < len(chain) else None,
                "top_ror": chain[-1],
            }
    return list(rows.values())


def name_index(orgs):
    """Normalised name -> ROR id, keeping only names that identify a single organisation."""
    index, ambiguous = {}, set()
    for rid, org in orgs.items():
        for label in org["labels"]:
            key = norm(label)
            words = key.split()
            if len(words) < 2 or len(key) < 8 or set(words) <= GENERIC:
                continue
            if key in index and index[key] != rid:
                ambiguous.add(key)
            index[key] = rid
    for key in ambiguous:
        del index[key]
    return index


def load_aliases():
    if not ALIASES.exists():
        return {}
    table = pd.read_csv(ALIASES, comment="#")
    return {norm(a): r for a, r in zip(table["alias"], table["ror"])}


def match_text(raw, aliases, index):
    key = norm(raw)
    for alias, rid in aliases.items():
        if alias in key:
            return rid, "alias"
    # longest part first: "MIT CSAIL" before "MIT" style matches on the most specific unit
    parts = sorted({norm(p) for p in re.split(r"[,;()]", raw)} | {key}, key=len, reverse=True)
    for part in parts:
        if part in index:
            return index[part], "ror_name"
    return None, None


class RorApi:
    def __init__(self):
        load_env()
        self.client = os.environ.get("ROR_CLIENT_ID") or None
        self.cache = load_json(API_CACHE, {})
        self.calls = 0

    def match(self, raw):
        if raw in self.cache:
            return self.cache[raw]
        if not self.client:
            return None
        for attempt in range(5):
            r = requests.get(ROR_API, params={"affiliation": raw}, headers={"Client-Id": self.client}, timeout=60)
            if r.status_code == 200:
                chosen = next((i for i in r.json().get("items", []) if i.get("chosen")), None)
                result = short_ror(chosen["organization"]["id"]) if chosen else None
                self.cache[raw] = result
                self.calls += 1
                if self.calls % 200 == 0:
                    save_json(API_CACHE, self.cache)
                time.sleep(0.2)
                return result
            time.sleep(30 * (attempt + 1))
        return None


def main():
    orgs = load_registry(download_dump())
    print(f"{len(orgs)} organisations in ROR", flush=True)
    index, aliases = name_index(orgs), load_aliases()
    api = RorApi()
    mentions = pd.read_parquet(DATA / "mentions.parquet")

    rows, source_counts = [], Counter()
    unresolved = Counter()
    known_names, known_countries = {}, {}  # organisations OpenAlex knows but the ROR dump does not
    for m in mentions.itertuples(index=False):
        found = {}
        for inst in json.loads(m.institutions):
            if inst.get("ror"):
                found[inst["ror"]] = "openalex"
                known_names[inst["ror"]] = inst.get("name")
                known_countries[inst["ror"]] = inst.get("country")
        if not found:
            for raw in json.loads(m.raw_affiliations):
                rid, how = match_text(raw, aliases, index)
                if not rid:
                    rid, how = api.match(raw), "ror_api"
                if rid:
                    found[rid] = how
                else:
                    unresolved[raw] += 1
        source_counts[next(iter(found.values())) if found else "none"] += 1
        for rid, how in found.items():
            org = orgs.get(rid)
            top = top_level(rid, orgs) if org else rid
            rows.append({"mention_id": m.mention_id, "arxiv_id": m.arxiv_id, "year": m.year, "ror": rid,
                         "org_name": org["name"] if org else known_names.get(rid, rid), "top_ror": top,
                         "top_name": orgs[top]["name"] if top in orgs else known_names.get(top, top),
                         "country": org["country"] if org else known_countries.get(rid), "source": how})
    if api.client:
        save_json(API_CACHE, api.cache)
    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "mention_orgs.parquet", index=False)
    organizations = pd.DataFrame(organization_rows(table["ror"].unique(), orgs, known_names, known_countries))
    organizations.to_parquet(DATA / "organizations.parquet", index=False)

    total = len(mentions)
    lines = [
        "# Phase 6: phân giải tổ chức", "",
        f"- Lượt tác giả: {total}",
        *[f"- Nguồn `{k}`: {v} ({v / total:.1%})" for k, v in source_counts.most_common()],
        f"- Tổ chức khác nhau: {table['ror'].nunique()}; cấp cao nhất: {table['top_ror'].nunique()}; "
        f"quốc gia: {table['country'].nunique()}",
        f"- Node Organization (gồm cả tổ chức cha): {len(organizations)}",
        f"- Chuỗi cơ quan chưa phân giải: {len(unresolved)} chuỗi khác nhau", "",
        "Tổ chức xuất hiện nhiều nhất:", "",
        *[f"- {name}: {count}" for name, count in table["top_name"].value_counts().head(15).items()], "",
    ]
    write_text_atomic(RESULTS / "phase_6_orgs.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
