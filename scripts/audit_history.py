"""Reconstruct weights on the 700 sampled historical edges. Name hits are review leads only."""
import json,sys,re,sqlite3
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
from lxml import html
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.common import ROOT,sha256,write_json,read_jsonl,normalise
from build_identity import OUT,orcid,oa,similar
from fetch_legacy_works import CACHE
from expand_review import CITATIONS,CONTEXT,read_sources,context


def byline_weight(kind,a,b,papers):
    count=0
    years=set()
    for p in papers:
        team=p['byline']
        if kind=="AFFILIATED_WITH":
            count+=sum(x["author"]==a and b in x["orgs"] for x in team)
            continue
        if len(team)<2 or len(team)>50:continue
        if kind=="FIRST_WITH_LAST":
            count+=team[0]["author"]==a and team[-1]["author"]==b
            continue
        for x,y in combinations(team,2):
            key="countries" if kind=="INTERNATIONAL_COAUTHOR" else "top_orgs"
            u,v=set(x[key])-{"",None},set(y[key])-{"",None}
            disjoint=bool(u and v and u.isdisjoint(v))
            if kind=="COLLABORATES_WITH":
                count+=disjoint and ((a in u and b in v) or (b in u and a in v))
            elif {x["author"],y["author"]}=={a,b}:
                if kind in ("CROSS_ORG_COAUTHOR","INTERNATIONAL_COAUTHOR") and not disjoint:continue
                count+=1
                years.add(p["year"])
    if kind=="FREQUENT_COAUTHOR" and (len(years)<2 or count<3):return 0
    return count


def citation_weight(kind,a,b,authors,support):
    if kind=="CO_CITED":
        n=sum(any(x!=y for x,y in product(v.get(a,set()),v.get(b,set()))) for v in support.values())
        return n if n>=2 else 0
    def directed(src,dst):
        return sum(len(v.get(dst,set())) for p,v in support.items() if src in authors[p])
    if kind=="MUTUAL_CITES":return min(directed(a,b),directed(b,a))
    return directed(a,b)


def bibliography(pid,name):
    aid=pid.split(":")[-1]
    forms=normalise(name).split()
    if len(forms)<2:return []
    patterns=[("full_name"," ".join(forms)),("initials"," ".join([w[0] for w in forms[:-1]]+forms[-1:]))]
    for folder in ("identity_cache","review_cache"):
        path=ROOT/"release-assets"/folder/(aid+".html")
        if not path.exists():continue
        meta=json.loads(path.with_suffix(".meta.json").read_text())
        if meta["sha256"]!=sha256(path) or meta['paper_id']!=aid:raise ValueError(aid)
        dom=html.parse(str(path),html.HTMLParser(encoding="utf-8",no_network=True))
        hits=[]
        for li in dom.xpath('//*[contains(concat(" ",normalize-space(@class)," ")," ltx_bibitem ")][@id]'):
            text=" ".join(li.text_content().split())
            for tier,needle in patterns:
                if " "+needle+" " in " "+normalise(text)+" ":
                    hits.append(dict(paper=pid,url=meta['final_url']+"#"+li.get('id'),match=tier,term=needle,sha256=meta["sha256"]))
                    break
        return hits
    return []


def works():
    queue=json.loads((CACHE/"work_ids.json").read_text())
    bypaper=defaultdict(list)
    fetched=set()
    for f in sorted(CACHE.glob("*.meta.json")):
        data=json.loads(f.read_text())
        path=f.with_name(f.name.replace(".meta.json",".json"))
        if sha256(path)!=data["sha256"]:raise ValueError(f.name)
        for x in json.loads(path.read_text())["results"]:
            wid=x["id"].split("/")[-1]
            if wid not in queue or wid in data.get("excluded",[]):continue
            fetched.add(wid)
            for ref in queue[wid]:
                bypaper[ref['paper_id']].append((ref,x,data['sha256']))
    print("OA",len(fetched),len(queue))
    return bypaper,len(fetched),len(queue)


def audit(base):
    papers=read_jsonl(ROOT/".local_review/ai/expanded.jsonl")
    records=[r for r in papers if r["task"]=="relations"]
    db=sqlite3.connect((base/"BTL-V2/data/curated/base5000_v1/graph.sqlite").resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    snapshot=base/"BTL-V2/data/curated/base5000_v1"
    if sha256(snapshot/"manifest.json")!=json.loads((ROOT/"data/focus3155/manifest.json").read_text())["source_manifest_sha256"]:
        raise ValueError("Wrong base")
    owners=defaultdict(set)
    for key,props in db.execute("SELECT id,props FROM nodes WHERE kind='Author'"):
        node=json.loads(props)
        for col,fn in (("orcids",orcid),("openalex_ids",oa)):
            for value in node.get(col) or []:
                if code:=fn(value):owners[code].add(key)
    paper,aff,_=read_sources(db,base)
    needed={p for r in records if r['evidence']['relation'] in CITATIONS for p in r["evidence"]["paper_ids"]}
    bypaper=defaultdict(list)
    work_by_event={}
    for raw, in db.execute("SELECT props FROM records WHERE kind='citation_events' AND json_extract(props,'$.citing_paper') IN ("+','.join('?'*len(needed))+")",sorted(needed)):
        r=json.loads(raw)
        work_by_event[r["citation_id"]]=(r["citing_paper"],r["cited_paper"])
        if r["cited_authors"]:bypaper[r["citing_paper"]].append(r)
    orgs=json.loads((OUT/"ror.json").read_text())["records"]
    extra,total,requested=works()
    results={}
    report=defaultdict(Counter)
    missing=Counter()
    for row in records:
        e=row["evidence"]
        a,b,k=e["source"],e["target"],e["relation"]
        s=e["source_records"]
        pids=set(e["paper_ids"])
        evidence=dict(kind=k,source=a,target=b,expected=e["weight"],paper_ids=sorted(pids),legacy_row_index=e.get("legacy_row_index"))
        if k in CONTEXT:
            actual=context(paper,aff,a,b,s["organization"])
            weight=actual["weight"] if actual and actual["kind"]==k else 0
            evidence.update(observed=actual,organization=s["organization"])
        elif k=="PART_OF":
            check=orgs[a]
            weight=int(check["status"]=="confirmed" and check["parent"]==b)
            evidence["registry"]=check["url"]
        elif k in CITATIONS:
            authors={p:{x["author"] for x in paper(p)["byline"]} for p in pids}
            supports=defaultdict(lambda:defaultdict(set))
            links=[]
            absent=not s["events"] and not any(s["references"].values())
            weak=[]
            for p in sorted(pids):
                targets=({a,b} if k=="CO_CITED" else ({b} if a in authors[p] else set()) | ({a} if k=="MUTUAL_CITES" and b in authors[p] else set()))
                for c in bypaper[p]:
                    for t in sorted(targets & set(c["cited_authors"])):
                        if k=="CO_CITED" and not c["target_resolved"]:continue
                        supports[p][t].add(c["cited_paper"])
                        links.append(dict(paper=p,target=t,work=c["cited_paper"],event=c["citation_id"]))
                if s["events"]:continue
                for t in sorted(targets):
                    name=e["source_name"] if t==a else e["target_name"]
                    for hit in bibliography(p,name):weak.append(dict(target=t,**hit))
                    node=json.loads(db.execute("SELECT props FROM nodes WHERE id=?",(t,)).fetchone()[0])
                    ids={oa(z) for z in (node.get("openalex_ids") or [])}-{""}
                    orcids={orcid(z) for z in (node.get("orcids") or [])}-{""}
                    for ref,w,sha in extra[p]:
                        for x in w["authorships"]:
                            author=x["author"]
                            who,oid=oa(author.get('id')),orcid(author.get("orcid"))
                            if not ((who and who in ids) or (oid and oid in orcids)):continue
                            safe=(ids=={who} and orcids=={oid} and owners[oid]==owners[who]=={t} and similar(name,author.get("display_name","")))
                            source,key=work_by_event[ref['event']]
                            if source!=p:raise ValueError("Wrong citing work")
                            if key in supports[p][t]:continue
                            if safe:supports[p][t].add(key)
                            record=dict(paper=p,target=t,work=key,url=w["id"],orcid=oid,openalex=who,event=ref["event"],field=ref["field"],match="two_ids" if safe else "partial_id",sha256=sha)
                            (links if safe else weak).append(record)
            weight=citation_weight(k,a,b,authors,supports)
            evidence.update(events=links,leads=weak,previously_missing=absent)
            if k=="CO_CITED":
                evidence["distinct_work_witnesses"]=sorted(p for p,v in supports.items() if any(x!=y for x,y in product(v.get(a,set()),v.get(b,set()))))
            else:
                evidence["forward"]=sum(len(v.get(b,set())) for p,v in supports.items() if a in authors[p])
                if k=="MUTUAL_CITES":
                    evidence["backward"]=sum(len(v.get(a,set())) for p,v in supports.items() if b in authors[p])
            if absent:
                level="id_record" if links else "partial_id" if any(w["match"]=="partial_id" for w in weak) else "name_only" if weak else "unresolved"
                missing[level]+=1
        else:
            weight=byline_weight(k,a,b,[paper(p) for p in sorted(pids)])
        state="reproduced" if weight and weight==e["weight"] else "policy_changed" if k in CONTEXT and actual and actual["kind"]!=k else "partial" if weight else "missing"
        evidence.update(observed_weight=weight,check=state)
        results[row["id"]]=evidence
        report[k][state]+=1
    db.close()
    if len(results)!=700:raise ValueError("Incomplete history")
    summary=dict(counts=Counter(r["check"] for r in results.values()),by_type=report,previously_missing=missing,oa_requested=requested,oa_fetched=total)
    summary["missing_weight_checks"]=Counter(x["check"] for x in results.values() if x.get("previously_missing"))
    profiles=json.loads((OUT/"authors.json").read_text())["profiles"]
    summary["byline_ambiguous"]=sum(x['kind'] in CITATIONS and any(profiles.get(i,{}).get('review') for i in [x['source'],x['target']]) for x in results.values())
    write_json(OUT/"history.json",results)
    write_json(ROOT/"reports/history_audit.json",summary)
    print(summary)
if __name__=="__main__":audit(Path(sys.argv[1]))
