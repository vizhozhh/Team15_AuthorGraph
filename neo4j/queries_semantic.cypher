// Chỉ ghép ba cạnh có bằng chứng trên cùng một bài.
MATCH (p:Paper {scope:'focus3155'})-[a:MENTIONS_METHOD]->(m:Method)
      -[r:CANDIDATE_USES_DATASET|CANDIDATE_USED_FOR]->(t),
      (p)-[b:MENTIONS_TASK|MENTIONS_DATASET]->(t)
WHERE p.id = r.paper_id AND a.paper_id = p.id AND b.paper_id = p.id
  AND a.layer = r.layer AND b.layer = r.layer AND r.status = 'machine_candidate'
RETURN p.title, m.name, type(r), t.name, r.usage, r.field, r.quote, r.start, r.end
ORDER BY p.title;

// Các lượt nhắc riêng, không dùng để suy ra phương pháp áp dụng trên dữ liệu.
MATCH (p:Paper {scope:'focus3155'})-[r:CANDIDATE_MENTION]->(e)
RETURN p.title, labels(e), e.name, r.origin, r.quote, r.match_start, r.match_end;
