"""Read-only checks of Focus3155 counts, aliases, and evidence from the published Cypher."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.neo4j_graph import connect, verify, DATA, SCOPE
from research_atlas.aliases import ORG_ALIASES, identity_report
from research_atlas.common import ROOT, write_json, read_jsonl


def check():
    driver, db = connect()
    with driver, driver.session(database=db) as session:
        stats = verify(driver, db)
        totals = {k: sum(stats[k].values()) for k in ("nodes", "edges")}
        assert totals == dict(nodes=18037, edges=504446) and len(stats["edges"]) == 22

        def queries(name):
            source = (ROOT / f"neo4j/queries_{name}.cypher").read_text().strip().rstrip(";")
            return [session.run(q).data() for q in source.split(";\n")]

        counts = list(map(len, queries("semantic")))
        assert counts == [182, 101]
        reviewed,accepted=queries("review")
        assert [(r["verdict"],r["pairs"],r["documents"],r["excerpts"]) for r in reviewed]==[
            ("both_reject",9,9,2),("both_support",160,158,87),("disagree",13,13,4)]
        assert len(accepted)==160
        write_json(ROOT/"reports/review_cypher.json",dict(reviewed=reviewed,accepted_paths=len(accepted)))
        social = queries("social")
        assert list(map(len, social)) == [11, 10, 1, 1] and social[2][0]["original_ids"] == 6
        assert social[3][0]["matched"] == social[3][0]["expected"] == 2251
        orgs = dict(
            session.run(
                "MATCH (n:Organization {scope:$s}) WHERE size(n.aliases)>0 RETURN n.id,n.aliases", s=SCOPE
            ).values()
        )
        assert orgs == {k: list(v) for k, v in ORG_ALIASES.items()}
        people = read_jsonl(DATA / "authors.jsonl")
        flags = {i for r in identity_report(people) for i in r["author_ids"]}
        authors = {
            a["id"]: [a.get("nameVariants") or [], bool(a.get("identity_flags") or a["id"] in flags)]
            for a in people
        }
        assert authors == {
            i: [names, flag]
            for i, names, flag in session.run(
                "MATCH (n:Author {scope:$s}) RETURN n.id,n.aliases,n.identity_review_required", s=SCOPE
            )
        }
        assert (
            session.run(
                "MATCH (:Organization {scope:$s})-[r:COLLABORATES_WITH]->(:Organization {scope:$s}) "
                "WHERE r.weight<>size(r.paper_ids) OR r.author_events<r.weight RETURN count(r)",
                s=SCOPE,
            ).single()[0]
            == 0
        )
        write_json(
            ROOT / "reports/semantic_cypher.json", dict(totals=totals, paths=counts[0], mentions=counts[1])
        )
        write_json(
            ROOT / "reports/social_cypher.json",
            dict(
                counts=social[0],
                top_orgs=social[1],
                gnn=social[2],
                frequent=social[3],
                orgs_with_aliases=len(orgs),
                verified_author_profiles=len(authors),
                flagged_authors=sum(v[1] for v in authors.values()),
            ),
        )
        print(totals, counts, social[3], len(orgs), len(authors))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    check()
