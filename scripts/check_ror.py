"""Archive ROR v2 responses and compare exact child/parent IDs, preserving legacy lineage."""
from datetime import datetime, timezone
import json, sys, time, re
from pathlib import Path
from collections import Counter
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT, read_jsonl, sha256, write_json
CACHE=ROOT/"release-assets/ror_v2"
OUT=ROOT/"data/verification"
def registry():
    focus=json.loads((ROOT/"data/social/registry.json").read_text())["parents"]
    sample={r["evidence"]["source"]:r["evidence"]["target"] for r in read_jsonl(ROOT/"evaluation/review/relations.jsonl") if r["evidence"]["relation"]=="PART_OF"}
    if any(focus[k]!=sample[k] for k in sample.keys()&focus.keys()):raise ValueError("Different registry versions")
    return focus,sample

def run():
    focus,sample=registry()
    CACHE.mkdir(parents=True,exist_ok=True)
    result={}
    with requests.Session() as client:
        client.headers['User-Agent']='ResearchAtlas/1.0 academic affiliation validation'
        for child,parent in (sample|focus).items():
            rid=child.split(":")[-1]
            if not re.fullmatch(r"0[a-z0-9]{8}",rid):raise ValueError(rid)
            url="https://api.ror.org/v2/organizations/"+rid
            path=CACHE/(rid+".json")
            meta=CACHE/(rid+".meta.json")
            if not meta.exists():
                time.sleep(.8)
                try:
                    r=client.get(url,timeout=(5,15),allow_redirects=False)
                    if r.status_code==429: raise SystemExit("Pause after 429")
                    if r.status_code!=200:
                        print(rid,r.status_code,flush=True)
                        continue
                    if r.json().get('id')!='https://ror.org/'+rid: raise ValueError(rid)
                    path.write_bytes(r.content)
                    write_json(meta,dict(url=url,sha256=sha256(path),retrieved_at=datetime.now(timezone.utc).isoformat()))
                except requests.RequestException as exc:
                    print(rid,type(exc).__name__,flush=True)
                    continue
            source=json.loads(meta.read_text())
            obj=json.loads(path.read_text())
            if source['sha256']!=sha256(path) or source['url']!=url or obj["id"]!="https://ror.org/"+rid:raise ValueError(rid)
            ids=sorted({"org:ror:"+r["id"].split("/")[-1] for r in obj["relationships"] if r["type"].lower()=="parent"})
            status="confirmed" if parent in ids else "other_parent" if ids else "no_parent_listed"
            result[child]=dict(parent=parent,observed=ids,status=status,registry_status=obj["status"],**source)
            if len(result)%40==0:print(len(result),flush=True)
    for child,parent in (sample|focus).items():
        if child not in result:result[child]=dict(parent=parent,status="unavailable")
    stats={name:Counter(result[k]["status"] for k in pool) for name,pool in (("focus",focus),("review",sample))}
    write_json(OUT/"ror.json",dict(summary=stats,records=result))
    print(stats)
if __name__=="__main__":run()
