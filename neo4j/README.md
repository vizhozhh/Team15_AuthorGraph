# Neo4j cho Focus3155

Dùng một instance riêng cho đồ thị ứng dụng. Sau khi cấu hình `.env`, chạy `docker compose up -d neo4j`, đợi dịch vụ sẵn sàng, rồi chạy `python scripts/load_focus3155_neo4j.py` và `python scripts/load_focus3155_neo4j.py --verify-only`. Không cần ZIP Base5000. [Truy vấn mẫu](queries_semantic.cypher) · [Báo cáo](../reports/SEMANTIC_FOCUS3155.md)

Bản Focus3155 hiện có 18.119 nút, 92.883 cạnh thuộc 12 loại (đúng các loại agent dùng để suy luận). Dữ liệu gốc `data/social/` còn 11 loại xã hội nhưng chỉ `COLLABORATES_WITH` và `PART_OF` được nạp. Kho cũ 22 loại rút gọn bằng `python scripts/trim_neo4j_relations.py` (mặc định chỉ đếm; thêm `--execute` để xóa). Chạy thêm `python scripts/check_focus_queries.py` để kiểm bí danh, số đếm và bài nguồn. [Quy tắc tính 11 quan hệ](../reports/SOCIAL_FOCUS3155.md) · [Truy vấn mạng cơ quan và tác giả](queries_social.cypher)

# Phục dựng Neo4j Base5000

Ứng dụng Streamlit dùng tập local 3.155 bài. Quy trình dưới đây nạp kho Neo4j 5.200 bài phục vụ truy vấn Cypher và đối chiếu báo cáo dữ liệu.

## Gói dữ liệu

Nhận tệp `BTL_V2_Base5000_v1.zip` (432.185.572 byte) kèm gói bàn giao và đặt vào `release-assets/` trong thư mục dự án. Tệp đi kèm riêng vì vượt giới hạn tệp lẻ của GitHub. Khi phân phối qua GitHub Releases hoặc hệ thống lưu trữ của nhóm, dùng đúng ZIP có mã sau.

```text
f586222f8d8561cadf77a5f81026140f117c91b57a1cdd70dfe7d9b8e24f1c5b  BTL_V2_Base5000_v1.zip
```

## Nạp và kiểm

Từ thư mục chứa `app.py`, sau khi cài các phụ thuộc theo README, kiểm ZIP rồi tạo `.env` từ mẫu. Điền mật khẩu riêng vào `NEO4J_PASSWORD`. Khi máy đã dùng cổng 7474 hoặc 7687, đổi `NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT` và cập nhật `NEO4J_URI` theo cổng Bolt.

```bash
.venv/bin/python scripts/restore_base5000.py release-assets/BTL_V2_Base5000_v1.zip --check-archive
cp -n .env.example .env
# Điền mật khẩu và các cổng trong .env trước khi chạy tiếp.
docker compose up -d neo4j
docker compose logs -f neo4j
```

Khi Neo4j thông báo đã sẵn sàng, thoát lệnh xem log bằng Ctrl+C và chạy hai lệnh dưới đây. Có thể để ZIP ở vị trí khác và truyền đường dẫn tương ứng.

```bash
.venv/bin/python scripts/restore_base5000.py release-assets/BTL_V2_Base5000_v1.zip
.venv/bin/python scripts/restore_base5000.py release-assets/BTL_V2_Base5000_v1.zip --verify-only
```

Script đọc hai luồng JSONL nén trực tiếp từ ZIP. Neo4j ghi dữ liệu và vị trí tiếp tục trong cùng giao dịch. Nếu bị gián đoạn, chạy lại lệnh nạp. Scope `btl-v2-base5000-fc7d8c5f8b11` được đặt trạng thái `published` sau khi đối chiếu **231.307 nút, 2.253.543 cạnh, 4 loại nút và 18 loại quan hệ**. Khi scope đã có trạng thái này, chạy lại sẽ kiểm số đếm theo loại. [Kết quả nạp từ cơ sở dữ liệu trống](../reports/neo4j_base5000_restore.json)

Mở Neo4j Browser theo cổng HTTP đã đặt rồi chạy từng khối truy vấn. Truy vấn cơ quan lọc theo `author_ids` trên cạnh có mã bằng chứng của chính bài báo. Tệp truy vấn 4.147 bài dành cho cơ sở dữ liệu đã chứa snapshot đối chiếu. [Truy vấn Base5000](queries_base5000.cypher) · [Truy vấn snapshot 4.147 bài](queries_bigdata.cypher)
