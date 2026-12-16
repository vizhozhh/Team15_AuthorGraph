"""Materialize only complete, grounded, explicitly linked candidate pairs."""
from collections import Counter
import json
import re

from qwen_semantic import OUT, MODEL, papers, proposals
from legacy_mentions import align
from research_atlas.common import ROOT, read_jsonl, write_json, write_jsonl, sha256
from research_atlas.semantic import RELATIONS, STATUS, entity_id, validate

from semantic_filters import linkage, supported


def materialize(row, docs):
    pid = row["paper_id"]
    item = {k:row[k] for k in ("paper_id","field","start","end","text_sha256","model","batch","position")}
    item["quote"] = docs[pid][row["field"]][row["start"]:row["end"]]
    item["spans"] = [dict(e,id=entity_id(e["kind"],e["name"])) for e in row["spans"]]
    item["relation"] = RELATIONS[item["spans"][1]["kind"]]
    item["status"] = STATUS
    validate(item, docs)
    return item


def main():
    docs, focus = papers()
    decisions = read_jsonl(OUT/"decisions.jsonl")
    enrichment = {r["paperId"] for r in read_jsonl(ROOT/"data/enrichment_300/papers.jsonl")}
    if len(focus)!=3155 or len(enrichment)!=300 or len(decisions)!=len(docs):
        raise ValueError("Incomplete source or Qwen run")
    ner = json.loads((ROOT/"reports/scier_ner.json").read_text())
    if sha256(OUT/"mentions.jsonl")!=ner["mentions_sha256"] or sha256(OUT/"scier.crfsuite")!=ner["model_sha256"]:
        raise ValueError("NER checkpoint mismatch")
    for row,task in zip(decisions,proposals(),strict=True):
        if any(row[k]!=v for k,v in task.items()) or row["model"]!=MODEL or type(row["accepted"])!=bool:
            raise ValueError("Decision does not match proposal")
        for e in row["spans"]:
            if "["+e["kind"][0]+":"+" ".join(e["name"].split())+"]" not in row["model_input"]:
                raise ValueError("Truncated entity")
    from verify_semantic import request
    from hashlib import sha256 as digest
    shortlist = [r for r in decisions if linkage(r)]
    rechecks = read_jsonl(OUT/"recheck.jsonl")
    data_rows = [r for r in shortlist if r["spans"][1]["kind"]=="Dataset"]
    verified = {}
    for row,check in zip(data_rows,rechecks,strict=True):
        if (any(check[k]!=row[k] for k in ("paper_id","batch","position")) or
                check["request_sha256"]!=digest(request(row)).hexdigest()):
            raise ValueError("Recheck mismatch")
        verified[row["paper_id"]] = check
    kept = []
    for row in shortlist:
        second = verified.get(row["paper_id"])
        if supported(row,second):
            r = materialize(row,docs)
            if second:
                r["recheck"] = second["judgment"]
                r["usage"] = ("pretrain" if re.search(r"pre[- ]?train",r["quote"],re.I)
                              else "evaluation" if second["judgment"]=="E" and re.search(
                              r"\b(?:test|evaluat|achiev|outperform|perform|experiment)",r["quote"],re.I) else "associated")
            kept.append(r)
    rows = [r for r in kept if r["paper_id"] in focus]
    write_jsonl(OUT/"relations.jsonl",rows)
    write_jsonl(OUT/"outside_focus.jsonl",[r for r in kept if r["paper_id"] not in focus])
    nodes = {e["id"]:e["kind"] for r in rows for e in r["spans"]}
    legacy = align(docs,focus)
    write_jsonl(OUT/"legacy_mentions.jsonl",legacy)
    nodes.update({r["id"]:r["kind"] for r in legacy})
    def counts(ids):
        subset = [r for r in decisions if r["paper_id"] in ids]
        pairs = [r for r in subset if len(r["spans"])==2]
        return dict(processed=len(subset), pair_proposals=len(pairs), single_span=sum(len(r["spans"])==1 for r in subset),
                    title_screen_only=sum(not r["spans"] for r in subset), qwen_positive_pairs=sum(r["accepted"] for r in pairs),
                    kept_pairs=sum(r["paper_id"] in ids for r in kept))
    info = dict(status=STATUS, model=MODEL, ner="SciER-BIO-CRF", human_annotations_completed=False,
                focus_manifest=sha256(ROOT/"data/focus3155/manifest.json"), focus=counts(focus),
                enrichment=counts(enrichment), dataset_rechecks=Counter(r["judgment"] for r in rechecks), overlap=len(focus & enrichment), unique_processed=len(docs),
                focus_candidate_nodes=Counter(nodes.values()), focus_candidate_relations=Counter(r["relation"] for r in rows),
                legacy_mentions=Counter(r["origin"] for r in legacy), focus_candidate_edges=3*len(rows)+len(legacy), files={f:sha256(OUT/f) for f in
                ("recheck.jsonl","legacy_mentions.jsonl","mentions.jsonl","scier.crfsuite","decisions.jsonl","relations.jsonl","outside_focus.jsonl")})
    write_json(OUT/"manifest.json",info)
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
