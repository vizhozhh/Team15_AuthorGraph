"""Versioned, reversible identity projection over the observed author-paper records."""
import sys,json,csv,re
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
from difflib import SequenceMatcher
from hashlib import sha256 as digest
import networkx as nx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT,normalise,read_jsonl,write_json,sha256
from research_atlas.corpus import VIEW,load_artifacts

OUT=ROOT/"data/verification"

def orcid(value):
    raw=(value or "").strip().rstrip("/").rsplit("/",1)[-1].replace("-","").upper()
    if not re.fullmatch("[0-9]{15}[0-9X]",raw):return ""
    n=0
    for digit in raw[:-1]:n=(n+int(digit))*2
    if "0123456789X"[(12-n%11)%11]!=raw[-1]:return ""
    return "-".join(raw[i:i+4] for i in range(0,16,4))

def oa(value):
    raw=(value or "").strip().rstrip("/").rsplit("/",1)[-1].upper()
    return raw if re.fullmatch("A[0-9]+",raw) else ""

def similar(x,y):
    a,b=[normalise(t).replace(" ","") for t in (x,y)]
    return bool(a and b and (a==b or (min(len(a),len(b))>=8 and a[0]==b[0] and SequenceMatcher(None,a,b).ratio()>=.88)))

def sources(base,papers,obs):
    path=base/"data/dataset/authorships.csv"
    hashes={path.name:sha256(path)}
    by_id={}
    with path.open(encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            key=("paper:arxiv:"+r["arxiv_id"],"author:legacy:"+r["author_id"],int(r["position"]))
            if key in by_id:raise ValueError("Duplicate observation")
            by_id[key]=r
    works={}
    for f in sorted({s for p in papers.values() if p["paperId"].startswith("paper:openalex:") for s in p["source_files"] if s.startswith("data/raw/openalex/")}):
        file=base/"BTL-V2"/f
        hashes[file.name]=sha256(file)
        doc=json.loads(file.read_text())
        for item in doc.get("results",[doc]):
            if item.get("authorships"):works[item["id"]]=(item["authorships"],file.name)
    result={}
    for r in obs:
        p,a,i=r["paper_id"],r["author_id"],r["position"]
        if p.startswith("paper:arxiv:"):
            source=path.name
            raw=by_id[p,a,i]
            if r["raw_name"]!=raw["name_in_paper"]:raise ValueError("Source byline mismatch")
            oid,aid=orcid(raw["orcid"]),oa(raw["openalex_id"])
            independent={orcid(raw[k]) for k in ("raw_orcid","tex_orcid")}-{""}
        else:
            entries,source=works[papers[p]["work_id"]]
            raw=entries[i]
            author=raw["author"]
            if not any(normalise(r["raw_name"])==normalise(x) for x in (author.get("display_name"),raw.get("raw_author_name")) if x):
                raise ValueError((p,i,r["raw_name"],author.get("display_name")))
            oid,aid=orcid(author.get("orcid")),oa(author.get("id"))
            independent=set()
        result[r["authorship_id"]]=dict(orcid=oid,openalex=aid,source=source,
              explicit_orcids=sorted(independent),conflict=bool(independent-{oid}))
    return result,hashes


def resolve(people,obs,records):
    grouped=defaultdict(list)
    paper_authors=defaultdict(set)
    for r in obs:
        grouped[r["author_id"]].append(r)
        paper_authors[r["paper_id"]].add(r["author_id"])
    sources=defaultdict(set)
    external=defaultdict(set)
    profiles={}
    bypair=defaultdict(list)
    for a,person in people.items():
        older=set()
        for field,fn in (("orcids",orcid),("openalex_ids",oa)):
            for value in person.get(field) or []:
                if code:=fn(value):
                    sources[code].add(a)
                    older.add(code)
        rows=grouped[a]
        records_a=[records[x["authorship_id"]] for x in rows]
        pairs={(r["orcid"],r["openalex"]) for r in records_a}
        oids={o for o,m in pairs if o}
        aids={m for o,m in pairs if m}
        conflict=any(x["conflict"] for x in records_a)
        for k in oids|aids:external[k].add(a)
        split=(not conflict and len(pairs)>1 and len(pairs)==len(oids)==len(aids) and all(o and m for o,m in pairs))
        if split: status="partitioned"
        elif conflict or len(oids)>1 or len(aids)>1:status="conflict"
        elif not oids and not aids:status="no_external_id"
        elif len(pairs)==1 and oids and aids:status="consistent_pair"
        else:status="partial"
        unmatched=sorted(older-(oids|aids))
        if status=="consistent_pair" and not unmatched and not person.get("identity_flags"):bypair[next(iter(pairs))].append(a)
        profiles[a]=dict(status=status,legacy_only_ids=unmatched,orcid_ids=sorted(oids),openalex_ids=sorted(aids),source_flag=bool(person.get("identity_flags")))
        for row in rows:
            item=records[row["authorship_id"]]
            item["profile_id"]=a if not split else a+"#"+item["openalex"]
    merged=[]
    for pair,members in sorted(bypair.items()):
        if len(members)<2 or any(external[z]!=set(members) or sources[z]-set(members) for z in pair):continue
        canonical=min(members,key=lambda i:(-len(grouped[i]),i))
        def features(a):
            papers={r["paper_id"] for r in grouped[a]}
            orgs={o for r in grouped[a] for o in r["organization_ids"]}
            coauthors=set().union(*(paper_authors[p] for p in papers))-set(members)
            return papers,orgs,coauthors
        tests=[]
        for a,b in combinations(sorted(members),2):
            pa,oa_,ca=features(a)
            pb,ob,cb=features(b)
            if pa&pb or not similar(people[a]["name"],people[b]["name"]) or not (oa_&ob or ca&cb):break
            tests.append(dict(left=a,right=b,shared_orgs=sorted(oa_&ob),shared_coauthors=sorted(ca&cb)))
        else:
            for a in members:
                profiles[a]['status']='linked'
                for row in grouped[a]:records[row["authorship_id"]]["profile_id"]=canonical
            merged.append(dict(members=sorted(members),profile=canonical,orcid=pair[0],openalex=pair[1],tests=tests))
    shared={k:sorted(v) for k,v in sources.items() if len(v)>1}
    for a,p in profiles.items():
        p["profile_ids"]=sorted({records[r["authorship_id"]]["profile_id"] for r in grouped[a]})
        p["shared_external"]=sorted(z for z in p["orcid_ids"]+p["openalex_ids"] if z in shared or len(external[z])>1)
        p["review"]=p["status"] in ("partitioned","conflict") or p["source_flag"] or bool(p["legacy_only_ids"]) or bool(p["shared_external"] and p["status"]!="linked")
    return profiles,merged,shared


def build(base):
    load_artifacts()
    people={a["id"]:a for a in read_jsonl(VIEW/"authors.jsonl")}
    obs=read_jsonl(VIEW/"authorships.jsonl")
    papers={p["paperId"]:p for p in read_jsonl(VIEW/"papers.jsonl")}
    records,hashes=sources(base,papers,obs)
    profiles,merges,shared=resolve(people,obs,records)
    grouped=defaultdict(set)
    for r in obs:
        pid=records[r["authorship_id"]]["profile_id"]
        if pid in grouped[r["paper_id"]]:raise ValueError("Collapsed coauthors")
        grouped[r["paper_id"]].add(pid)
    source_profile={(r["paper_id"],r["author_id"]):records[r["authorship_id"]]["profile_id"] for r in obs}
    graph=nx.Graph()
    with (VIEW/"coauthor.csv").open(encoding="utf-8-sig") as f:
        for e in csv.DictReader(f):
            for p in json.loads(e["paper_ids"]):
                u,v=source_profile[p,e["source"]],source_profile[p,e["target"]]
                if u==v:raise ValueError("Collapsed coauthors")
                graph.add_edge(u,v)
    stats=dict(authors=len(people),observations=len(records),legacy_only_ids=sum(bool(p["legacy_only_ids"]) for p in profiles.values()),observed_profiles=len(set(r["profile_id"] for r in records.values())),
        statuses=Counter(x["status"] for x in profiles.values()),source_shared=Counter("openalex" if z.startswith("A") else "orcid" for z in shared),
        merged_groups=len(merges),review=sum(p['review'] for p in profiles.values()),linked_byline=sum(bool(r["openalex"] or r["orcid"]) for r in records.values()),
        projected_coauthor=dict(nodes=len(graph),edges=graph.size(),largest=len(max(nx.connected_components(graph),key=len))))
    write_json(OUT/"authors.json",dict(focus=sha256(VIEW/"manifest.json"),sources=hashes,profiles=profiles,byline=records))
    write_json(ROOT/"reports/author_resolution.json",dict(summary=stats,groups=merges,shared=shared))
    print(stats)
if __name__=="__main__":build(Path(sys.argv[1]))
