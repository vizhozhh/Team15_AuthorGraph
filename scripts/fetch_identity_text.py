"""Fetch a bounded queue of Focus papers plus citation witnesses from the historical audit."""
from collections import Counter
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT, read_jsonl, write_json
from fetch_review_text import fetch

FOLDER=ROOT/"release-assets/identity_cache"

def queue(limit):
    focus=ROOT/"data/focus3155"
    known=set(json.loads((ROOT/"data/reviewed/contexts.json").read_text())["documents"])
    known.update(e["paper_id"] for e in json.loads((ROOT/"data/reviewed/html_pilot.json").read_text())["entries"])
    ids={p['paperId'] for p in read_jsonl(focus/"papers.jsonl")}
    risk={p['id'] for p in read_jsonl(focus/"authors.jsonl") if p.get("identity_flags")}
    shared={i for r in json.loads((ROOT/"data/social/identity_conflicts.json").read_text()) for i in r["author_ids"]}
    sample={x["evidence"]["author_id"] for k in ("bridges","identity") for x in read_jsonl(ROOT/f"evaluation/review/{k}.jsonl")}
    missing=set()
    score=Counter()
    for r in read_jsonl(ROOT/".local_review/ai/expanded.jsonl"):
        e=r["evidence"]
        src=e["source_records"]
        if "references" in src:
            if not src["events"] and not any(src["references"].values()):
                missing.update(e["paper_ids"])
            score.update(e["paper_ids"])
    for r in read_jsonl(focus/"authorships.jsonl"):
        a=r["author_id"]
        score[r['paper_id']]+=1000*(a in shared)+40*(a in risk)+4*(a in sample)
    choices=sorted((p for p in (ids|missing)-known if p.startswith("paper:arxiv:")),key=lambda p:(p not in missing,-score[p],p))
    return choices[:limit]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=420)
    args=parser.parse_args()
    ids=queue(args.limit)
    write_json(FOLDER/"queue.json",ids)
    fetch([p.split(":")[-1] for p in ids],FOLDER)
