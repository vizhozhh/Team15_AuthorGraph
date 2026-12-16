"""Recompute the eleven social relations on provisional profiles. Keep the released layer intact."""
import sys,json,gzip
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT,read_jsonl,write_json
from research_atlas.corpus import VIEW,load_artifacts
from research_atlas.social import rows,projections,artifacts,TYPES
from research_atlas.verification import OUT

def fingerprint(k,a,b,props):
    return sha256(json.dumps([k,a,b,props.get("organization_id"),props["weight"],sorted(props["paper_ids"]),props.get("overlap_years")],separators=(",",":")).encode()).digest()

def build():
    load_artifacts()
    artifacts()
    identity=json.loads((OUT/"authors.json").read_text())
    ror=json.loads((OUT/"ror.json").read_text())["records"]
    profiles=identity["profiles"]
    registry=json.loads((ROOT/"data/social/registry.json").read_text())
    parents=registry["parents"]
    papers={r["paperId"]:r["year"] for r in read_jsonl(VIEW/"papers.jsonl")}
    obs=read_jsonl(VIEW/"authorships.jsonl")
    affiliation=defaultdict(lambda:defaultdict(set))
    review=set()
    for r in obs:
        old=r["author_id"]
        a=identity["byline"][r["authorship_id"]]["profile_id"]
        if profiles[old]["review"]:review.add(a)
        r["author_id"]=a
        for org in r["organization_ids"]:
            affiliation[org,a][papers[r["paper_id"]]].add(r["paper_id"])
    events=read_jsonl(VIEW/"citation_events.jsonl")
    before,after,affected,stable,old_risk=Counter(),Counter(),Counter(),Counter(),Counter()
    original=set()
    for row in rows():
        k,a,b,props=row["kind"],row["a"],row["b"],row["props"]
        before[k]+=1
        if any(profiles.get(i,{}).get("review") for i in (a,b)):old_risk[k]+=1
        original.add(fingerprint(k,a,b,props))
    if len(original)!=sum(before.values()):raise ValueError("Duplicate published edges")
    stage=OUT/"projected.tmp"
    with gzip.GzipFile(str(stage),"wb",compresslevel=5,mtime=0) as stream:
        for k,a,b,props in projections(papers,obs,events,registry):
            after[k]+=1
            if fingerprint(k,a,b,props) in original:stable[k]+=1
            if a in review or b in review:
                props["identity_review_required"]=True
                affected[k]+=1
            if k=="PART_OF":
                if ror[a]["parent"]!=b:raise ValueError(a)
                props.update(provenance=ror[a]["url"],ror_check=ror[a]["status"])
            if "organization_id" in props:
                org=props["organization_id"]
                left,right=affiliation[org,a],affiliation[org,b]
                common=sorted(left.keys()&right.keys())
                if common!=props["overlap_years"] or (k=="COLLEAGUE_OF")!=bool(common):raise ValueError((org,a,b))
                props.update(years_a=sorted(left),years_b=sorted(right))
            stream.write((json.dumps(dict(kind=k,a=a,b=b,props=props),separators=(",",":"))+"\n").encode())
    if set(after)!=TYPES:raise ValueError("Missing layer")
    stage.replace(OUT/"projected.jsonl.gz")
    report=dict(published=before,projected=after,stable=stable,published_review=old_risk,projected_review=affected,
      totals=dict(published=sum(before.values()),projected=sum(after.values()),stable=sum(stable.values()),published_review=sum(old_risk.values()),projected_review=sum(affected.values())))
    write_json(ROOT/"reports/projected_history.json",report)
    print(report["totals"])

if __name__=="__main__":build()
