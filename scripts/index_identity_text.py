"""Validate the supplemental corpus. Preserve the previous evaluation snapshot."""
import json,re
from collections import Counter,defaultdict
from build_review_text import CONTACT,parse,ROOT,DATA,normalise,read_jsonl,sha256,write_json
from fetch_identity_text import FOLDER
from build_identity import OUT

def compact(t):return normalise(t).replace(" ","")

def build():
    previous=json.loads((ROOT/"data/reviewed/contexts.json").read_text())['documents']
    for e in json.loads((ROOT/"data/social/html_index.json").read_text())["entries"]:
        previous.setdefault(e["paper_id"],dict(format="html",keywords=e["keywords"]))
    papers={p["paperId"]:p for p in read_jsonl(DATA/"papers.jsonl")}
    byline=defaultdict(list)
    for a in read_jsonl(DATA/"authorships.jsonl"):byline[a["paper_id"]].append(a)
    ids=json.loads((FOLDER/'queue.json').read_text())
    if len(set(ids))!=len(ids) or set(ids)&previous.keys():raise ValueError("Duplicate paper")
    failed={}
    entries={}
    outside={}
    seen=[]
    for pid in ids:
        aid=pid.split(":")[-1]
        meta=json.loads((FOLDER/(aid+'.meta.json')).read_text())
        if meta["status"]!="fetched":
            failed[pid]="download"
            continue
        fmt=meta["format"]
        url=meta["final_url"]
        path=FOLDER/(aid+"."+fmt)
        if meta["paper_id"]!=aid or sha256(path)!=meta["sha256"] or url!=f"https://arxiv.org/{fmt}/{aid}":raise ValueError(pid)
        item=dict(format=fmt,url=url,sha256=meta["sha256"],retrieved_at=meta["retrieved_at"])
        if pid not in papers:
            outside[pid]=item
            continue
        head,blocks,raw=parse(path)
        if not blocks:
            failed[pid]="body"
            continue
        title=papers[pid]["title"]
        match="title"
        prefix=compact(head)
        authors=[a["authorship_id"] for a in byline[pid] if len(compact(a["raw_name"]))>=5 and compact(a["raw_name"]) in prefix]
        if not compact(title) or compact(title) not in prefix:
            if not authors or len(set(normalise(title).split())&set(normalise(head).split()))<4:
                failed[pid]="title"
                continue
            match="arxiv_id_author_title_terms"
        kw=re.sub(r"^\s*(?:key\s*words?|index terms)\s*[:—–-]?\s*","",raw,flags=re.I)
        if len(kw)>550 or CONTACT.search(raw):kw=raw=""
        keys=[k.strip().rstrip(".") for k in re.split("[,;•]",kw) if k.strip()]
        local=FOLDER/"blocks"/(aid+".json")
        write_json(local,blocks)
        entries[pid]=dict(**item,match=match,blocks=len(blocks),blocks_sha256=sha256(local),chars=sum(len(x[2]) for x in blocks),keyword_block=raw,keywords=keys,header_name_hits=authors)
        seen.extend(authors)
    pool=previous|entries
    report=dict(queue=len(ids),historical_only=len(outside),before=len(previous),added=len(entries),total=len(pool),coverage=len(pool)/len(papers),formats=Counter(e['format'] for e in pool.values()),match=Counter(e["match"] for e in entries.values()),header_name_hits=len(seen),papers_with_keywords=sum(bool(e['keywords']) for e in pool.values()),keywords=sum(len(e['keywords']) for e in pool.values()),failed=failed)
    write_json(OUT/"fulltext.json",dict(documents=entries,historical_only=outside))
    write_json(ROOT/"reports/identity_fulltext.json",report)
    print(report)

if __name__=="__main__":build()
