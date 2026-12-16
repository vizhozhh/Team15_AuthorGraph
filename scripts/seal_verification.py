"""Validate source links, then pin the overlays to the unchanged Focus manifest."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.verification import OUT,VIEW,ROOT,read_jsonl,sha256
from research_atlas.common import write_json

def seal():
    files=["data/verification/"+n+".json" for n in ("authors","fulltext","history","ror")]
    files+=["reports/projected_history.json","data/verification/projected.jsonl.gz"]
    files+=["data/social/registry.json","data/social/html_index.json","data/reviewed/contexts.json",
            "reports/author_resolution.json","reports/history_audit.json","reports/identity_fulltext.json"]
    focus=sha256(VIEW/"manifest.json")
    info=json.loads((OUT/"authors.json").read_text())
    obs=read_jsonl(VIEW/"authorships.jsonl")
    if info["focus"]!=focus or set(info["byline"])!={r["authorship_id"] for r in obs} or set(info["profiles"])!={r["author_id"] for r in obs}:raise ValueError("Incomplete identity index")
    for r in obs:
        if info["byline"][r["authorship_id"]]["profile_id"] not in info["profiles"][r["author_id"]]["profile_ids"]:raise ValueError("Wrong byline")
    full=json.loads((OUT/"fulltext.json").read_text())
    papers={p["paperId"] for p in read_jsonl(VIEW/"papers.jsonl")}
    if set(full["documents"])-papers or papers&full["historical_only"].keys():raise ValueError("Wrong cohort")
    for pid,doc in full['documents'].items():
        stem=pid.split(':')[-1]
        cache=ROOT/"release-assets/identity_cache"
        if sha256(cache/(stem+"."+doc['format']))!=doc['sha256'] or sha256(cache/"blocks"/(stem+".json"))!=doc["blocks_sha256"]:raise ValueError(pid)
    ids={x['id'] for x in read_jsonl(ROOT/"evaluation/review/relations.jsonl")}
    if ids!=set(json.loads((OUT/"history.json").read_text())):raise ValueError("Wrong review items")
    write_json(OUT/"manifest.json",dict(focus=focus,files={name:sha256(ROOT/name) for name in files}))

if __name__=="__main__":seal()
