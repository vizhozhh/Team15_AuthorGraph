"""Fetch only public OpenAlex work IDs backed by the historical citing papers."""
import json,re,sys,time,sqlite3
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256 as digest
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT,sha256,read_jsonl,write_json
CACHE=ROOT/"release-assets/legacy_works"

def queue(base):
    cases=read_jsonl(ROOT/".local_review/ai/expanded.jsonl")
    ids={p for row in cases for e in [row["evidence"]] if 'references' in e['source_records'] and not e['source_records']['events'] for p in e['paper_ids']}
    db=sqlite3.connect((base/'BTL-V2/data/curated/base5000_v1/graph.sqlite').resolve().as_uri()+"?immutable=1&mode=ro",uri=True)
    works={}
    for raw, in db.execute("SELECT props FROM records WHERE kind='citation_events' AND json_extract(props,'$.citing_paper') IN ("+','.join('?'*len(ids))+")",sorted(ids)):
        r=json.loads(raw)
        for proof in r["proofs"]:
            if proof.get('target_work_id'):
                wid=proof['target_work_id'].rsplit('/',1)[-1]
                if re.fullmatch("W[0-9]+",wid):
                    works.setdefault(wid,[]).append(dict(paper_id=r['citing_paper'],event=r["citation_id"],field=proof["field"],source=proof["work_id"]))
    db.close()
    return works

def run(base):
    CACHE.mkdir(exist_ok=True,parents=True)
    items=queue(base)
    write_json(CACHE/"work_ids.json",items)
    cached=set()
    for meta in CACHE.glob('*.meta.json'):
        data=json.loads(meta.read_text())
        path=meta.with_name(meta.name.replace('.meta.json','.json'))
        if sha256(path)!=data['sha256']:raise ValueError(path.name)
        cached.update(item['id'].split('/')[-1] for item in json.loads(path.read_text())['results'] if item['id'].split('/')[-1] not in data.get('excluded',[]))
    ids=sorted(set(items)-cached)
    print(len(items),len(ids),flush=True)
    with requests.Session() as client:
        for start in range(0,len(ids),50):
            group=ids[start:start+50]
            key=digest(json.dumps(group).encode()).hexdigest()
            file=CACHE/(key+".json")
            meta=CACHE/(key+".meta.json")
            if meta.exists() and json.loads(meta.read_text())["sha256"]==sha256(file):continue
            time.sleep(1.1)
            r=client.get("https://api.openalex.org/works",params={"filter":"openalex_id:"+"|".join(group),"select":"id,title,doi,authorships","per_page":50},timeout=30)
            if r.status_code!=200:raise SystemExit(f"Stopped at {start} status {r.status_code}")
            extra=sorted({x["id"].split("/")[-1] for x in r.json()["results"]}-set(group))
            file.write_bytes(r.content)
            write_json(meta,dict(url=r.url,excluded=extra,sha256=sha256(file),retrieved_at=datetime.now(timezone.utc).isoformat()))
            print(start,len(r.json()["results"]),flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
