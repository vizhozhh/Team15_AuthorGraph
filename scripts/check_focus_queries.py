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
        stats = verify(driver, db, strict=True)      # raises unless the types are exactly the 12 kept
        totals = {k: sum(stats[k].values()) for k in ("nodes", "edges")}
        assert totals == dict(nodes=18119, edges=92883) and len(stats["edges"]) == 12

        def queries(name):
            source = (ROOT / f"neo4j/queries_{name}.cypher").read_text().strip().rstrip(";")
            return [session.run(q).data() for q in source.split(";\n")]

        counts = list(map(len, queries("semantic")))
        assert all(counts), counts          # co-mentions and mentions exist; exact counts are written to the report
        social = queries("social")
        assert list(map(len, social)) == [2, 10, 1] and social[2][0]["original_ids"] == 6
        assert {r["kind"]: r["edges"] for r in social[0]} == {"COLLABORATES_WITH": stats["edges"]["COLLABORATES_WITH"],
                                                              "PART_OF": stats["edges"]["PART_OF"]}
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
            ROOT / "reports/semantic_cypher.json", dict(totals=totals, comentions=counts[0], mentions=counts[1])
        )
        write_json(
            ROOT / "reports/social_cypher.json",
            dict(
                counts=social[0],
                top_orgs=social[1],
                gnn=social[2],
                orgs_with_aliases=len(orgs),
                verified_author_profiles=len(authors),
                flagged_authors=sum(v[1] for v in authors.values()),
            ),
        )
        print(totals, counts, len(orgs), len(authors))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for audit")
    check()
