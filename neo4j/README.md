# Hướng dẫn Đồ thị Neo4j Focus3155

Kho Neo4j của hệ thống (`scope = focus3155`) chứa **18.119 nút** thuộc **9 nhãn thực thể** và **92.883 cạnh** thuộc **12 loại quan hệ**, đồng bộ trực tiếp với toàn bộ tập dữ liệu cục bộ của ứng dụng.

## 1. Lược đồ đồ thị (`scope = focus3155`)

- **Nút (`18.119`):** `Author` (`12.817`), `Paper` (`3.155`), `Organization` (`1.719`, gồm `1.665` cơ quan trên bài và `54` tổ chức cấp trên theo ROR), `Method` (`177`), `Task` (`120`), `Country` (`80`), `Dataset` (`28`), `Topic` (`21`), `Venue` (`2`).
- **Quan hệ (`92.883` cạnh · `12` loại):**
  - **Nhóm nền (`85.421` cạnh):** `COAUTHOR_WITH` (`41.630`), `AUTHORED` (`16.988`), `AFFILIATED_WITH` (`16.659`), `HAS_TOPIC` (`4.450`), `CITES` (`2.106`), `PUBLISHED_IN` (`1.923`), `BASED_IN` (`1.665`).
  - **Nhóm tổ chức (`7.098` cạnh):** `COLLABORATES_WITH` (`6.904`), `PART_OF` (`194`).
  - **Nhóm ngữ nghĩa NLP (`364` cạnh):** `MENTIONS_METHOD` (`182`), `MENTIONS_TASK` (`162`), `MENTIONS_DATASET` (`20`).

*(Gói dữ liệu cục bộ `data/social/` còn lưu đầy đủ `421.966` cạnh của 11 quan hệ xã hội dẫn xuất để đối chiếu ngoại tuyến; Neo4j chỉ nạp trực tiếp các quan hệ phục vụ truy vấn và suy luận đa bước.)*

## 2. Khởi chạy và nạp dữ liệu

Từ thư mục gốc dự án (sau khi đã cài `requirements.txt`):

```bash
cp -n .env.example .env
# Đặt NEO4J_PASSWORD (và đổi cổng NEO4J_HTTP_PORT / NEO4J_BOLT_PORT nếu cổng 7474/7687 đang bận)
docker compose up -d neo4j

# Nạp và xác minh toàn vẹn số đếm từng loại nút/cạnh
.venv/bin/python scripts/load_focus3155_neo4j.py
.venv/bin/python scripts/load_focus3155_neo4j.py --verify-only

# Kiểm tra truy vấn bí danh, số đếm và truy nguyên bài nguồn
.venv/bin/python scripts/check_focus_queries.py
```

## 3. Bộ truy vấn Cypher mẫu & Báo cáo đối chiếu

Mở Neo4j Browser theo cổng HTTP đã cấu hình (mặc định `http://localhost:7474`) và chạy các bộ truy vấn mẫu:

- [Truy vấn thực thể & đường ngữ nghĩa 2 bước](queries_semantic.cypher) · [Báo cáo ngữ nghĩa](../reports/SEMANTIC_FOCUS3155.md)
- [Truy vấn mạng cộng tác cơ quan & tác giả](queries_social.cypher) · [Báo cáo mạng xã hội](../reports/SOCIAL_FOCUS3155.md)
- [Truy vấn đối chiếu định danh theo lượt ký & ROR](queries_identity.cypher) · [Số đếm Neo4j đã kiểm chứng](../reports/neo4j_focus3155.json)
