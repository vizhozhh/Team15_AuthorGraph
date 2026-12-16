"""Align historical extractions. A named mention alone never implies experimental use."""
import json
from hashlib import sha256
import re
from zipfile import ZipFile

from research_atlas.common import ROOT, read_jsonl
from research_atlas.semantic import STATUS,entity_id,validate_mention


def align(docs,focus):
    def row(pid,kind,name,start,end,i,j,origin,key):
        text = docs[pid]["abstract"]
        item = dict(paper_id=pid,kind=kind,name=name,id=entity_id(kind,name),field="abstract",
                    quote=text[start:end], start=start,end=end,match_start=i,match_end=j,
                    status=STATUS, origin=origin, evidence_id=key,text_sha256=sha256(text.encode()).hexdigest())
        validate_mention(item,docs)
        return item
    items = []
    for r in read_jsonl(ROOT/"data/enrichment_300/entity_candidates.jsonl"):
        item = row(r["paper_id"],r["candidate_type"],r["mention"],r["quote_start"],r["quote_end"],
                   r["start"],r["end"],"rule_300",r["candidate_id"])
        if item["text_sha256"]!=r["text_sha256"] or item["quote"]!=r["quote"]:
            raise ValueError("Rule evidence mismatch")
        if item["paper_id"] in focus:
            items.append(item)
    with ZipFile(ROOT/"slm_extraction/kaggle_qwen35/btl_qwen35_inputs.zip") as archive:
        fields = {r["paper_id"]:r["fields"] for r in map(json.loads,archive.read("asia/papers.jsonl").splitlines())}
    for r in read_jsonl(ROOT/"slm_extraction/b2_round2_final/merged_candidate_asia_edges.jsonl"):
        pid = "paper:arxiv:"+r["paper_id"]
        if pid not in focus:
            continue
        raw = fields[r["paper_id"]]
        key = sha256(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        text = docs[pid]["abstract"]
        name = r["target_name"]
        if (key!=r["source_text_sha256"] or r["field"]!="abstract" or raw["abstract"]!=text
                or text[r["start"]:r["end"]]!=r["quote"] or name not in r["quote"]):
            raise ValueError("Kaggle evidence mismatch")
        if re.search(r"\b(classification|detection|prediction|data)$",name,re.I):
            continue
        i = text.index(name,r["start"],r["end"])
        items.append(row(pid,"Dataset",name,r["start"],r["end"],i,i+len(name),"qwen9b_asia84",key))
    return items
