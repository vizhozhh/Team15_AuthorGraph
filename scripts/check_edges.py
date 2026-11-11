"""Phase 7c: recompute the logic-only relations independently with DuckDB SQL and compare with the CSVs.

These relations involve no NLP decision of their own, so the check is whether the code that derives
them is right. Two separate implementations (pandas/Python and SQL) must give the same edges.

Output: results/phase_7_check.md
"""
import duckdb

from common import DATA, EDGES, RESULTS, write_text_atomic

MENTIONS = (DATA / "mentions.parquet").as_posix()
CLUSTERS = (DATA / "author_clusters.parquet").as_posix()
ORGS = (DATA / "mention_orgs.parquet").as_posix()

BASE = f"""
CREATE TEMP VIEW m AS
  SELECT x.mention_id, x.arxiv_id, x.position, x.n_authors, x.year, c.author_id
  FROM read_parquet('{MENTIONS}') x JOIN read_parquet('{CLUSTERS}') c USING (mention_id);
CREATE TEMP VIEW co AS
  SELECT LEAST(a.author_id, b.author_id) AS source, GREATEST(a.author_id, b.author_id) AS target,
         a.arxiv_id, a.year, a.mention_id AS m1, b.mention_id AS m2
  FROM m a JOIN m b ON a.arxiv_id = b.arxiv_id AND a.position < b.position
  WHERE a.n_authors <= 50 AND a.author_id <> b.author_id;
CREATE TEMP VIEW orgs AS SELECT DISTINCT mention_id, top_ror, country FROM read_parquet('{ORGS}');
CREATE TEMP VIEW units AS SELECT DISTINCT mention_id, arxiv_id, ror FROM read_parquet('{ORGS}');
CREATE TEMP TABLE spans AS
  SELECT o.ror, m.author_id, min(m.year) AS first_year, max(m.year) AS last_year
  FROM read_parquet('{ORGS}') o JOIN m USING (mention_id) GROUP BY 1, 2;
CREATE TEMP VIEW org_pairs AS
  SELECT a.author_id AS source, b.author_id AS target, a.ror,
         LEAST(a.last_year, b.last_year) - GREATEST(a.first_year, b.first_year) + 1 AS overlap
  FROM spans a JOIN spans b ON a.ror = b.ror AND a.author_id < b.author_id;
"""

CHECKS = {
    "COAUTHOR_WITH": "SELECT source, target, count(*) AS w FROM co GROUP BY 1, 2",
    "FREQUENT_COAUTHOR": """SELECT source, target, count(*) AS w FROM co GROUP BY 1, 2
                            HAVING count(*) >= 3 AND count(DISTINCT year) >= 2""",
    "FIRST_WITH_LAST": """SELECT a.author_id AS source, b.author_id AS target, count(*) AS w
                          FROM m a JOIN m b ON a.arxiv_id = b.arxiv_id
                          WHERE a.position = 0 AND b.position = b.n_authors - 1 AND b.position > 0
                            AND a.n_authors <= 50 AND a.author_id <> b.author_id
                          GROUP BY 1, 2""",
    "CROSS_ORG_COAUTHOR": """SELECT source, target, count(*) AS w FROM co
        WHERE EXISTS (SELECT 1 FROM orgs WHERE mention_id = m1) AND EXISTS (SELECT 1 FROM orgs WHERE mention_id = m2)
          AND NOT EXISTS (SELECT 1 FROM orgs x JOIN orgs y USING (top_ror) WHERE x.mention_id = m1 AND y.mention_id = m2)
        GROUP BY 1, 2""",
    "INTERNATIONAL_COAUTHOR": """SELECT source, target, count(*) AS w FROM co
        WHERE EXISTS (SELECT 1 FROM orgs WHERE mention_id = m1 AND country IS NOT NULL)
          AND EXISTS (SELECT 1 FROM orgs WHERE mention_id = m2 AND country IS NOT NULL)
          AND NOT EXISTS (SELECT 1 FROM orgs x JOIN orgs y USING (country) WHERE x.mention_id = m1 AND y.mention_id = m2)
        GROUP BY 1, 2""",
    "COLLEAGUE_OF": "SELECT source, target, ror AS r, overlap AS w FROM org_pairs WHERE overlap > 0",
    "FORMER_SAME_ORG": "SELECT source, target, ror AS r, 1 - overlap AS w FROM org_pairs WHERE overlap <= 0",
    "AFFILIATED_WITH": """SELECT m.author_id AS source, u.ror AS target, count(DISTINCT u.arxiv_id) AS w
        FROM units u JOIN m USING (mention_id) GROUP BY 1, 2""",
    "COLLABORATES_WITH": """SELECT LEAST(x.top_ror, y.top_ror) AS source, GREATEST(x.top_ror, y.top_ror) AS target,
               count(DISTINCT co.arxiv_id) AS w
        FROM co JOIN orgs x ON x.mention_id = m1 JOIN orgs y ON y.mention_id = m2
        WHERE NOT EXISTS (SELECT 1 FROM orgs p JOIN orgs q USING (top_ror) WHERE p.mention_id = m1 AND q.mention_id = m2)
        GROUP BY 1, 2""",
}


# Compared on these columns instead of source, target and weight
OTHER_COLUMNS = {"COLLEAGUE_OF": "source, target, rorId AS r, overlapYears AS w",
                 "FORMER_SAME_ORG": "source, target, rorId AS r, gapYears AS w"}


def main():
    con = duckdb.connect()
    # Neo4j runs on the same machine: stay small and spill to disk rather than fail
    con.execute(f"SET memory_limit='3GB'; SET preserve_insertion_order=false; SET temp_directory='{(DATA / 'duckdb_tmp').as_posix()}'")
    con.execute(BASE)
    lines = ["# Phase 7: kiểm tra chéo pandas với DuckDB", "",
             "| Quan hệ | Python | SQL | Khác nhau | Kết quả |", "|---|---|---|---|---|"]
    failed = False
    for rel, sql in CHECKS.items():
        path = (EDGES / f"{rel}.csv").as_posix()
        if (EDGES / f"{rel}.csv").stat().st_size < 3:  # relation with no edges: nothing to read
            n_sql = con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0]
            failed |= n_sql > 0
            lines.append(f"| {rel} | 0 | {n_sql} | {n_sql} | {'khớp' if n_sql == 0 else 'LỆCH'} |")
            continue
        con.execute(f"CREATE OR REPLACE TEMP VIEW py AS SELECT {OTHER_COLUMNS.get(rel, 'source, target, weight AS w')} FROM read_csv_auto('{path}', header=true, all_varchar=false)")
        con.execute(f"CREATE OR REPLACE TEMP VIEW q AS {sql}")
        n_py = con.execute("SELECT count(*) FROM py").fetchone()[0]
        n_sql = con.execute("SELECT count(*) FROM q").fetchone()[0]
        diff = con.execute("""SELECT count(*) FROM (
            (SELECT * FROM py EXCEPT SELECT * FROM q) UNION ALL (SELECT * FROM q EXCEPT SELECT * FROM py))""").fetchone()[0]
        same = diff == 0 and n_py == n_sql
        failed |= not same
        lines.append(f"| {rel} | {n_py} | {n_sql} | {diff} | {'khớp' if same else 'LỆCH'} |")
    lines.append("")
    write_text_atomic(RESULTS / "phase_7_check.md", "\n".join(lines))
    print("\n".join(lines))
    if failed:
        raise SystemExit("Python and SQL disagree")


if __name__ == "__main__":
    main()
