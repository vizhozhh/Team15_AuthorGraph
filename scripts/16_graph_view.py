"""Write a stand-alone page to look at a part of the graph, with one switch per relation.

The whole graph has nearly 2 million edges and cannot be drawn, so this takes the most connected authors, their
organisations, and every edge among those nodes, read from Neo4j. Names only, never emails.

Output: results/graph_view.html
"""
import json
import os

from neo4j import GraphDatabase

from common import RESULTS, load_env, write_text_atomic

TOP_AUTHORS = 40
COLOURS = {
    "COAUTHOR_WITH": "#1f77b4", "FREQUENT_COAUTHOR": "#0b3c6f", "FIRST_WITH_LAST": "#17becf",
    "COLLEAGUE_OF": "#2ca02c", "FORMER_SAME_ORG": "#98df8a", "CROSS_ORG_COAUTHOR": "#9467bd",
    "INTERNATIONAL_COAUTHOR": "#e377c2", "CITES": "#b0b0b0", "SELF_CITES": "#7f7f7f", "MUTUAL_CITES": "#d62728",
    "CO_CITED": "#bcbd22", "AFFILIATED_WITH": "#ff7f0e", "PART_OF": "#8c564b", "COLLABORATES_WITH": "#c49c94",
}
MEANING = {
    "COAUTHOR_WITH": "Viết chung", "FREQUENT_COAUTHOR": "Viết chung ≥ 3 bài, ≥ 2 năm", "FIRST_WITH_LAST": "Tác giả đầu → tác giả cuối",
    "COLLEAGUE_OF": "Cùng đơn vị, có năm trùng", "FORMER_SAME_ORG": "Cùng đơn vị, năm không trùng",
    "CROSS_ORG_COAUTHOR": "Viết chung, khác tổ chức", "INTERNATIONAL_COAUTHOR": "Viết chung, khác quốc gia",
    "CITES": "A trích dẫn B", "SELF_CITES": "Tự trích dẫn", "MUTUAL_CITES": "Trích dẫn lẫn nhau", "CO_CITED": "Được cùng trích dẫn",
    "AFFILIATED_WITH": "Tác giả → tổ chức", "PART_OF": "Đơn vị → tổ chức lớn", "COLLABORATES_WITH": "Hai tổ chức hợp tác",
}
SHOWN_AT_START = {"COAUTHOR_WITH", "AFFILIATED_WITH", "PART_OF"}
DIRECTED = {"FIRST_WITH_LAST", "CITES", "AFFILIATED_WITH", "PART_OF"}

PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Đồ thị tác giả</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
:root { --bg:#fff; --fg:#1b1f24; --muted:#59636e; --line:#d8dee4; --panel:#f6f8fa; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f1419; --fg:#e6edf3; --muted:#9aa5b1; --line:#30363d; --panel:#161b22; } }
* { box-sizing:border-box; }
body { margin:0; font:14px/1.45 system-ui,sans-serif; background:var(--bg); color:var(--fg); display:flex; height:100vh; }
aside { width:330px; flex:none; overflow:auto; padding:16px; border-right:1px solid var(--line); background:var(--panel); }
h1 { font-size:18px; margin:0 0 4px; } h2 { font-size:13px; margin:18px 0 6px; color:var(--muted); font-weight:600; }
.note { color:var(--muted); font-size:12px; margin:0; }
label { display:grid; grid-template-columns:auto 14px 1fr auto; gap:6px; align-items:center; padding:3px 0; cursor:pointer; }
.dot { width:12px; height:12px; border-radius:3px; }
.count { color:var(--muted); font-variant-numeric:tabular-nums; font-size:12px; text-align:right; }
.name { font-size:13px; font-weight:600; } .mean { display:block; font-size:11px; font-weight:400; color:var(--muted); }
#graph { flex:1; min-width:0; }
#detail { white-space:pre-wrap; font-size:12px; }
.legend span { display:inline-block; margin-right:12px; font-size:12px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; }
@media (max-width:760px) { body { flex-direction:column; height:auto; } aside { width:100%; border-right:0; border-bottom:1px solid var(--line); } #graph { height:75vh; flex:none; } }
</style></head><body>
<aside>
<h1>Đồ thị tác giả và tổ chức</h1>
<p class="note">Toàn bộ: __TOTALS__. Trang này chỉ vẽ một phần nhỏ: __SHOWN__.</p>
<p class="legend" style="margin:10px 0 0"><span><i style="background:#f59e0b"></i>Tác giả</span><span><i style="background:#3b82f6"></i>Tổ chức</span></p>
<h2>Loại cạnh (số trong phần vẽ / toàn bộ)</h2>
<div id="switches"></div>
<h2>Đang chọn</h2>
<p class="note" id="detail">Bấm vào một node hoặc cạnh để xem chi tiết. Kéo để di chuyển, cuộn để phóng to.</p>
</aside>
<div id="graph"></div>
<script>
const DATA = __DATA__;
const nodes = new vis.DataSet(DATA.nodes);
const edges = new vis.DataSet([]);
const on = new Set(DATA.start);
function refresh() { edges.clear(); edges.add(DATA.edges.filter(e => on.has(e.type))); }
const box = document.getElementById("switches");
for (const r of DATA.relations) {
  const row = document.createElement("label");
  const input = document.createElement("input");
  input.type = "checkbox"; input.checked = on.has(r.type);
  input.onchange = () => { input.checked ? on.add(r.type) : on.delete(r.type); refresh(); };
  const dot = document.createElement("span"); dot.className = "dot"; dot.style.background = r.colour;
  const name = document.createElement("span"); name.className = "name"; name.textContent = r.type;
  const mean = document.createElement("span"); mean.className = "mean"; mean.textContent = r.meaning; name.appendChild(mean);
  const count = document.createElement("span"); count.className = "count"; count.textContent = r.shown.toLocaleString("vi") + " / " + r.total.toLocaleString("vi");
  row.append(input, dot, name, count); box.appendChild(row);
}
refresh();
const fg = getComputedStyle(document.documentElement).getPropertyValue("--fg").trim();
const network = new vis.Network(document.getElementById("graph"), {nodes, edges}, {
  nodes: {shape: "dot", font: {color: fg, size: 13}, borderWidth: 0},
  edges: {smooth: false, width: 1.3},
  physics: {solver: "forceAtlas2Based", forceAtlas2Based: {gravitationalConstant: -70, springLength: 120}, stabilization: {iterations: 200}},
  interaction: {hover: true, tooltipDelay: 150}
});
network.once("stabilizationIterationsDone", () => network.setOptions({physics: false}));
const detail = document.getElementById("detail");
network.on("click", p => {
  if (p.nodes.length) { detail.textContent = nodes.get(p.nodes[0]).info; }
  else if (p.edges.length) {
    const e = edges.get(p.edges[0]);
    detail.textContent = e.type + "\\n" + nodes.get(e.from).label + " — " + nodes.get(e.to).label + "\\n" + e.info;
  }
});
</script></body></html>
"""


def describe(properties):
    """Properties of an edge as short text; the evidence list is cut to a few paper ids."""
    parts = []
    for key, value in sorted(properties.items()):
        if key == "evidence":
            parts.append(f"bài: {', '.join(value[:5])}" + (f" và {len(value) - 5} bài nữa" if len(value) > 5 else ""))
        else:
            parts.append(f"{key}: {value}")
    return "\n".join(parts)


def main():
    load_env()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    with driver.session() as s:
        totals = {r["t"]: r["c"] for r in s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c")}
        n_authors = s.run("MATCH (a:Author) RETURN count(a) AS c").single()["c"]
        n_orgs = s.run("MATCH (o:Organization) RETURN count(o) AS c").single()["c"]
        authors = s.run("""MATCH (a:Author)-[:COAUTHOR_WITH]-()
                           WITH a, count(*) AS degree ORDER BY degree DESC, a.authorId LIMIT $n
                           RETURN a.authorId AS id, a.name AS name, degree, a.nPapers AS papers, a.orgs AS orgs,
                                  a.topics[..8] AS topics, a.orcids AS orcids""", n=TOP_AUTHORS).data()
        ids = [a["id"] for a in authors]
        orgs = s.run("""MATCH (a:Author)-[:AFFILIATED_WITH]->(o:Organization) WHERE a.authorId IN $ids
                        WITH DISTINCT o OPTIONAL MATCH (o)-[:PART_OF]->(p:Organization)
                        WITH collect(o) + collect(p) AS all UNWIND all AS x WITH DISTINCT x
                        RETURN x.rorId AS id, x.name AS name, x.country AS country, x.nAuthors AS n""", ids=ids).data()
        org_ids = [o["id"] for o in orgs]
        links = s.run("""MATCH (a)-[r]->(b)
                         WHERE (a.authorId IN $ids OR a.rorId IN $orgs) AND (b.authorId IN $ids OR b.rorId IN $orgs)
                         RETURN coalesce(a.authorId, a.rorId) AS a, coalesce(b.authorId, b.rorId) AS b,
                                type(r) AS t, properties(r) AS p""", ids=ids, orgs=org_ids).data()
    driver.close()

    nodes = [{"id": a["id"], "label": a["name"], "value": a["degree"], "color": "#f59e0b",
              "info": f"Tác giả: {a['name']}\nSố bài trong bộ dữ liệu: {a['papers']}\nSố đồng tác giả: {a['degree']}\n"
                      f"ORCID: {', '.join(a['orcids']) or 'không có'}\nTổ chức: {', '.join(a['orgs'][:5])}\n"
                      f"Từ khoá: {', '.join(a['topics'])}"} for a in authors]
    nodes += [{"id": o["id"], "label": o["name"], "value": 4, "shape": "square", "color": "#3b82f6",
               "info": f"Tổ chức: {o['name']}\nQuốc gia: {o['country']}\nSố tác giả toàn đồ thị: {o['n']}\nROR: {o['id']}"} for o in orgs]
    edges = [{"from": l["a"], "to": l["b"], "type": l["t"], "color": COLOURS[l["t"]], "info": describe(l["p"]),
              **({"arrows": "to"} if l["t"] in DIRECTED else {})} for l in links]
    shown = {t: sum(1 for l in links if l["t"] == t) for t in totals}
    relations = [{"type": t, "colour": COLOURS.get(t, "#64748b"), "meaning": MEANING.get(t, "Quan hệ tri thức bổ sung"), "shown": shown[t], "total": totals[t]}
                 for t in sorted(totals, key=lambda x: -totals[x])]
    data = {"nodes": nodes, "edges": edges, "relations": relations, "start": sorted(SHOWN_AT_START)}
    total_text = f"{n_authors:,} tác giả, {n_orgs:,} tổ chức, {sum(totals.values()):,} cạnh"
    shown_text = f"{TOP_AUTHORS} tác giả có nhiều đồng tác giả nhất, {len(orgs)} tổ chức của họ, {len(links):,} cạnh"
    page = (PAGE.replace("__TOTALS__", total_text).replace("__SHOWN__", shown_text)
            .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")))
    write_text_atomic(RESULTS / "graph_view.html", page)
    print(f"{len(nodes)} nodes, {len(edges)} edges, {len(page) // 1024} KB")
    print({t: shown[t] for t in sorted(shown)})


if __name__ == "__main__":
    main()
