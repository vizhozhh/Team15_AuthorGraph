// Đếm các cặp theo kết quả AI và số nguồn toàn văn.
MATCH (m:Method {scope:'focus3155'})-[r:CANDIDATE_USED_FOR|CANDIDATE_USES_DATASET]->(t {scope:'focus3155'})
RETURN r.ai_status AS verdict, count(r) AS pairs, count(r.fulltext_url) AS documents, count(r.context_quote) AS excerpts
ORDER BY verdict;

// Cặp được hai AI cùng ủng hộ, ràng buộc theo đúng một bài.
MATCH (p:Paper {scope:'focus3155'})-[a:MENTIONS_METHOD]->(m:Method)
      -[r:CANDIDATE_USED_FOR|CANDIDATE_USES_DATASET]->(t),
      (p)-[b:MENTIONS_TASK|MENTIONS_DATASET]->(t)
WHERE r.ai_status='both_support' AND p.id=r.paper_id AND a.paper_id=p.id AND b.paper_id=p.id
RETURN p.id, m.name, t.name, r.usage, r.quote, r.context_quote, r.context_link;
