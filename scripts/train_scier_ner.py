"""Train BIO CRF on bundled SciER train only. No test labels enter the model."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import pycrfsuite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, write_json, write_jsonl, sha256

OUT = ROOT / "data/semantic"
ZIP = ROOT / "slm_extraction/kaggle_qwen35/btl_qwen35_inputs.zip"
TOKEN = re.compile(r"\w+|[^\w\s]")
TYPES = ("Method", "Dataset", "Task")


def features(ws):
    lower = [w.lower() for w in ws]
    shapes = [re.sub(r"(.)\1+", r"\1", re.sub("[0-9]", "0", re.sub("[a-z]", "x", re.sub("[A-Z]", "X", w)))) for w in ws]
    for i, w in enumerate(ws):
        x = ["bias", "prefix=" + lower[i][:3], "suffix=" + lower[i][-3:], "suffix4=" + lower[i][-4:],
             "capital=" + str(w.istitle()), "acronym=" + str(w.isupper()), "mixed=" + str(w.isalpha() and not
             (w.istitle() or w.isupper() or w.islower())), "digit=" + str(any(c.isdigit() for c in w))]
        for j in (-2, -1, 0, 1, 2):
            k = i+j
            if 0 <= k < len(ws):
                x += [f"{j}w={lower[k]}", f"{j}s={shapes[k]}"]
            else:
                x.append(f"{j}boundary")
        yield x


def example(row):
    ws = TOKEN.findall(row["sentence"])
    tags = ["O"] * len(ws)
    for name, kind in sorted(row["ner"], key=lambda e: -len(e[0])):
        part = TOKEN.findall(name)
        if not part or kind not in TYPES:
            continue
        for i in range(len(ws)-len(part)+1):
            if ws[i:i+len(part)] == part and all(t == "O" for t in tags[i:i+len(part)]):
                tags[i:i+len(part)] = ["B-"+kind] + ["I-"+kind] * (len(part)-1)
    return list(features(ws)), tags


def spans(tags):
    i = 0
    while i < len(tags):
        t = tags[i]
        i += 1
        if t == "O":
            continue
        start = i-1
        while i < len(tags) and tags[i] == "I-"+t[2:]:
            i += 1
        yield start, i, t[2:]


def score(tagger, rows):
    stats = Counter()
    for r in rows:
        x, gold = example(r)
        true, pred = set(spans(gold)), set(spans(tagger.tag(x)))
        for label, items in (("gold", true), ("pred", pred), ("tp", true & pred)):
            for _, _, k in items:
                stats[k, label] += 1
                stats["micro", label] += 1
    result = {}
    for k in (*TYPES, "micro"):
        g, p, t = (stats[k, s] for s in ["gold", "pred", "tp"])
        result[k] = dict(gold=g, predicted=p, correct=t, precision=round(t/max(p,1),4),
                         recall=round(t/max(g,1),4), f1=round(2*t/max(g+p,1),4))
    return result


def extract(tagger, papers):
    for p in papers:
        for field in ("title", "abstract"):
            text = p.get(field) or ""
            digest = hashlib.sha256(text.encode()).hexdigest()
            for sent in re.finditer(r"\S.*?(?:(?<=[.!?])(?=\s+[A-Z])|\Z)", text, re.S):
                tokens = list(TOKEN.finditer(text, sent.start(), sent.end()))
                if not tokens:
                    continue
                tags = tagger.tag(list(features([t.group() for t in tokens])))
                for i, j, kind in spans(tags):
                    a, b = tokens[i].start(), tokens[j-1].end()
                    yield dict(paper_id=p["paperId"], field=field, kind=kind, name=text[a:b],
                               start=a, end=b, sentence_start=sent.start(), sentence_end=sent.end(),
                               text_sha256=digest, confidence=round(min(tagger.marginal(tags[t], t)
                                                                       for t in range(i,j)), 5))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    model = OUT / "scier.crfsuite"
    with zipfile.ZipFile(ZIP) as z:
        def split(name):
            return [json.loads(l) for l in z.read(f"scier/{name}.jsonl").splitlines()]
        train = split("train")
        trainer = pycrfsuite.Trainer(verbose=False)
        for r in train:
            trainer.append(*example(r))
        trainer.set_params({"c1": .1, "c2": .2, "max_iterations": 70, "feature.possible_transitions": True})
        trainer.train(str(model))
        tagger = pycrfsuite.Tagger()
        tagger.open(str(model))
        scores = {name: score(tagger, split(name)) for name in ("dev", "test", "test_ood")}
    print(scores, flush=True)
    focus = read_jsonl(ROOT / "data/focus3155/papers.jsonl")
    ids = {p["paperId"] for p in focus}
    extra = [p for p in read_jsonl(ROOT / "data/enrichment_300/papers.jsonl") if p["paperId"] not in ids]
    rows = list(extract(tagger, focus + extra))
    write_jsonl(OUT / "mentions.jsonl", rows)
    report = dict(model="SciER-BIO-CRF", train_sentences=len(train), input_zip_sha256=sha256(ZIP),
                  model_sha256=sha256(model), mentions_sha256=sha256(OUT/"mentions.jsonl"),
                  evaluation="exact token spans after longest-first alignment of SciER names", scores=scores,
                  focus_processed=len(focus), additional_enrichment_processed=len(extra),
                  focus_mentions=Counter(r["kind"] for r in rows if r["paper_id"] in ids))
    write_json(ROOT / "reports/scier_ner.json", report)
    print(report["focus_mentions"])


if __name__ == "__main__":
    main()
