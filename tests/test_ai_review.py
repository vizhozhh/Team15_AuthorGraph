"""Only synthetic decisions in a temporary directory. Do not write to the reviewer database."""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from ai_review import DEST, compare, export


def test_blind_ai_packets_and_matching(tmp_path):
    export(tmp_path)
    outputs = []
    contents = []
    codes = set()
    for version in ("A","B"):
        filename = f"review_{version}.zip"
        with ZipFile(tmp_path/filename) as z, ZipFile(DEST/filename) as shipped:
            assert z.namelist()==shipped.namelist()
            assert all(z.read(p)==shipped.read(p) for p in z.namelist())
            groups = {name:[json.loads(line) for line in z.read(name).splitlines()]
                      for name in z.namelist() if name.endswith(".jsonl")}
        assert (tmp_path/f"pilot_{version}.md").read_bytes()==(DEST/f"pilot_{version}.md").read_bytes()
        allrows = [r for rows in groups.values() for r in rows]
        assert len(allrows)==1282
        assert all(0<len(rows)<=20 for rows in groups.values())
        assert all(not {"model","status","confidence","label","accepted","judgment"} & r["evidence"].keys()
                   for r in allrows)
        ids = {r["id"] for r in allrows}
        assert len(ids)==1282 and not codes.intersection(ids)
        codes.update(ids)
        contents.append({name:sorted(json.dumps(r["evidence"],sort_keys=True) for r in rows)
                         for name,rows in groups.items()})
        pilot = groups["00_pilot.jsonl"]
        assert Counter(r["evidence"]["target_type"] for r in pilot)=={"Dataset":10,"Task":10}
        outputs.append(tmp_path/(version+".jsonl"))
        labels = [{"id":r["id"],"label":"support","reason":"synthetic test"} for r in pilot]
        if version=="B":
            labels[0]["label"]="reject"
            labels[1]["label"]="uncertain"
        outputs[-1].write_text("".join(json.dumps(item)+"\n" for item in labels))
    assert contents[0]==contents[1]
    summary = compare(*outputs)
    assert summary["source"]=="AI_only" and summary["paired"]==20 and len(summary["needs_review"])==2
    assert sum(g["uncertain_either"] for g in summary["groups"].values())==1
    assert sum(g["disagree_decisive"] for g in summary["groups"].values())==1
    with pytest.raises(ValueError):
        compare(outputs[0],outputs[0])
    lines = outputs[-1].read_text().splitlines()
    for bad in (lines[:-1],lines+lines[:1]):
        outputs[-1].write_text("\n".join(bad))
        with pytest.raises(ValueError):
            compare(*outputs)
