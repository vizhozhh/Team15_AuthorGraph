// Đếm theo loại, tách các cạnh cần rà soát danh tính.
MATCH (a {scope:'focus3155'})-[r {layer:'focus-social-v1'}]->(b {scope:'focus3155'})
RETURN type(r) AS kind, count(*) AS edges, count(CASE WHEN r.identity_review_required THEN 1 END) AS flagged
ORDER BY kind;

// Tần suất cộng tác tính theo bài, kèm bài nguồn.
MATCH (a:Organization {scope:'focus3155'})-[r:COLLABORATES_WITH]->(b:Organization {scope:'focus3155'})
WITH a,b,r ORDER BY size(r.paper_ids) DESC, a.id, b.id LIMIT 10
UNWIND r.paper_ids AS pid MATCH (p:Paper {scope:'focus3155', id:pid})
RETURN a.name, b.name, count(DISTINCT p) AS papers, r.author_events AS author_events, collect(DISTINCT p.title) AS titles
ORDER BY papers DESC;

// Các biến thể GNN quan sát trong dấu vết bằng chứng.
MATCH (m:Method {scope:'focus3155'}) WHERE 'GNN' IN m.aliases
RETURN m.name, m.observed, size(m.source_ids) AS original_ids;

// Cặp tác giả cộng tác thường xuyên, đối chiếu cùng ký từng bài.
MATCH (a:Author {scope:'focus3155'})-[r:FREQUENT_COAUTHOR]->(b:Author {scope:'focus3155'})
UNWIND r.paper_ids AS pid
OPTIONAL MATCH (a)-[:AUTHORED]->(p:Paper {scope:'focus3155',id:pid})<-[:AUTHORED]-(b)
RETURN count(*) AS expected, count(p) AS matched;
