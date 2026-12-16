// Phương pháp và bài toán/bộ dữ liệu cùng được MỘT bài nhắc tới (đồng xuất hiện trong bài, KHÔNG khẳng định phương pháp dùng cho bài toán).
MATCH (p:Paper {scope:'focus3155'})-[a:MENTIONS_METHOD]->(m:Method),
      (p)-[b:MENTIONS_TASK|MENTIONS_DATASET]->(t)
WHERE a.paper_id = p.id AND b.paper_id = p.id AND a.layer = b.layer
RETURN p.title, m.name, type(b) AS kind, t.name, a.quote AS method_quote, b.quote AS target_quote
ORDER BY p.title;

// Các lượt nhắc tới phương pháp, bài toán, bộ dữ liệu (ứng viên do máy trích xuất, chưa duyệt).
MATCH (p:Paper {scope:'focus3155'})-[r:MENTIONS_METHOD|MENTIONS_TASK|MENTIONS_DATASET]->(e)
RETURN p.title, type(r) AS kind, e.name, r.quote;
