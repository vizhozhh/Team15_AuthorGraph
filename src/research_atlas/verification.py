"""Reversible Focus overlay. Only paper-level observations drive author lookups."""
from collections import defaultdict
from functools import lru_cache
import json
from .common import ROOT,read_jsonl,sha256
from .corpus import VIEW

OUT=ROOT/"data/verification"

@lru_cache(maxsize=1)
def manifest():
    meta=json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
    if meta["focus"]!=sha256(VIEW/"manifest.json"):
        raise ValueError("Wrong verification snapshot")
    return meta

@lru_cache(maxsize=None)
def verified(name):
    path=ROOT/name
    if sha256(path)!=manifest()["files"][name]:
        raise ValueError("Changed verification source "+name)
    return json.loads(path.read_text(encoding="utf-8"))

@lru_cache(maxsize=1)
def documents():
    docs=dict(verified("data/reviewed/contexts.json")["documents"])
    for row in verified("data/social/html_index.json")["entries"]:
        pid=row['paper_id']
        if pid in docs and docs[pid]["sha256"]!=row["html_sha256"]:raise ValueError(pid)
        docs.setdefault(pid,dict(url=row["url"],format="html",sha256=row["html_sha256"],keywords=row["keywords"]))
    extra=verified("data/verification/fulltext.json")["documents"]
    if docs.keys()&extra.keys():raise ValueError("Duplicate full text")
    return docs|extra

@lru_cache(maxsize=1)
def authors():
    info=verified("data/verification/authors.json")
    if info["focus"]!=manifest()["focus"]:raise ValueError("Wrong identity base")
    return info

@lru_cache(maxsize=1)
def identity_index():
    data=authors()
    by_code=defaultdict(list)
    by_author=defaultdict(list)
    for r in read_jsonl(VIEW/"authorships.jsonl"):
        i=r['authorship_id']
        obs=data['byline'][i]
        record=dict(**obs,author=r["author_id"],paper=r["paper_id"],name=r["raw_name"],orgs=r["organization_ids"],observation=i)
        by_author[r['author_id']].append(record)
        for code in (obs["orcid"],obs["openalex"]):
            if code:by_code[code].append(record)
    return dict(by_code),dict(by_author)

def sync_verification(driver,database,check_only=False):
    from .neo4j_graph import SCOPE
    info=authors()
    parents=verified("data/social/registry.json")["parents"]
    ror=verified("data/verification/ror.json")["records"]
    author_rows=[dict(id=k,props=dict(profile_ids=r["profile_ids"],resolution_status=r["status"],
        resolution_review=r["review"],normalized_orcids=r["orcid_ids"],normalized_openalex_ids=r["openalex_ids"],
        legacy_only_ids=r["legacy_only_ids"])) for k,r in info["profiles"].items()]
    hits={i for doc in documents().values() for i in doc.get("header_name_hits",[])}
    observations=[]
    for r in read_jsonl(VIEW/"authorships.jsonl"):
        i=r["authorship_id"]
        v=info["byline"][i]
        observations.append(dict(id=i,a=r["author_id"],p=r["paper_id"],props=dict(profile_id=v["profile_id"],
            observed_orcid=v["orcid"],observed_openalex=v["openalex"],explicit_id_conflict=v["conflict"],
            header_name_hit=i in hits)))
    org_rows=[]
    for k,parent in parents.items():
        v=ror[k]
        if v["parent"]!=parent:raise ValueError(k)
        org_rows.append(dict(id=k,props=dict(historical_parent_id=parent,ror_check=v["status"],
            ror_parents=v.get("observed",[]),ror_url=v.get("url",""),ror_checked_at=v.get("retrieved_at",""),ror_sha256=v.get("sha256",""))))
    texts=[dict(id=k,props=dict(fulltext_url=v["url"],fulltext_sha256=v["sha256"],fulltext_format=v["format"])) for k,v in documents().items()]
    tables=[
        ("author_resolution","(n:Author {scope:$s,id:i.id})",author_rows),
        ("byline_resolution","(:Author {scope:$s,id:i.a})-[n:AUTHORED {authorship_id:i.id}]->(:Paper {scope:$s,id:i.p})",observations),
        ("ror_checks","(n:Organization {scope:$s,id:i.id})",org_rows),
        ("fulltext_papers","(n:Paper {scope:$s,id:i.id})",texts)]
    report={}
    with driver.session(database=database) as session,session.begin_transaction() as tx:
        for name,pattern,rows in tables:
            fields=list(rows[0]["props"])
            for start in range(0,len(rows),1000):
                batch=rows[start:start+1000]
                query="UNWIND $batch AS i MATCH "+pattern+(" " if check_only else " SET n += i.props ")+ "RETURN i.id,[key IN $keys | n[key]]"
                actual=tx.run(query,batch=batch,s=SCOPE,keys=fields).values()
                expected=[[r["id"],[r["props"][f] for f in fields]] for r in batch]
                if sorted(actual)!=sorted(expected):raise ValueError("Incorrect verification data "+name)
            report[name]=len(rows)
        for label,field,total in (("Paper","fulltext_url",len(texts)),("Organization","ror_check",len(org_rows))):
            count=tx.run(f"MATCH (n:{label} {{scope:$s}}) WHERE n.{field} IS NOT NULL RETURN count(n)",s=SCOPE).single()[0]
            if count!=total:raise ValueError("Unexpected overlay "+label)
        tx.commit()
    return report
