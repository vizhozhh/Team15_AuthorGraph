# Focus3155 Public sau khi khôi phục 11 quan hệ

Nghiệm thu ngày 16/12/2026 trên Neo4j Public, scope `focus3155`. [Số đếm trực tiếp](neo4j_focus3155.json) · [Kiểm nguồn](social_focus3155.json) · [Kết quả Cypher](social_cypher.json) · [Truy vấn mẫu](../neo4j/queries_social.cypher)

## Số liệu dùng cho báo cáo

| Lớp | Nút | Cạnh | Loại cạnh |
| --- | ---: | ---: | ---: |
| Nền Focus gồm Paper, Author, Organization và Topic | 17.658 | 81.833 | 5 |
| Ứng viên Method, Task, Dataset đã gộp bí danh | 325 | 647 | 6 |
| Quan hệ xã hội và 54 tổ chức cấp trên bổ sung | 54 | 421.966 | 11 |
| **Tổng** | **18.037** | **504.446** | **22** |

Giữ đúng [3.155 bài](../data/focus3155/manifest.json) gồm 1.923 bài chọn theo hội nghị và 1.232 bài theo từ khóa lĩnh vực trong tiêu đề. Có 12.817 tác giả, 1.665 cơ quan xuất hiện trực tiếp, 54 cơ quan chỉ dùng để nối cây trực thuộc, 21 chủ đề, 177 phương pháp, 120 bài toán và 28 bộ dữ liệu. Lần nạp trước có 17.999 nút và 82.480 cạnh. Chênh lệch số nút bằng 54 tổ chức mới trừ 16 ID trùng cách viết.

**Khi phân tích mạng đồng tác giả**, dùng 10.866 tác giả có cạnh và 41.630 cặp trong `coauthor.csv`. Thành phần lớn nhất có 4.233 tác giả và 20.419 cạnh. 369.224 cạnh cùng cơ quan chiếm khoảng 73,2% toàn đồ thị. Nếu coi đó là cộng tác, các tác giả có thể được nối tắt chỉ vì tên cơ quan. PageRank đồng tác giả, Louvain, k-core, đường cộng tác và kiểm thế giới nhỏ vẫn tính theo mạng đồng tác giả riêng.

**Khi phân tích mạng cơ quan**, dùng `COLLABORATES_WITH` vô hướng theo cơ quan cấp cao nhất. Có 1.282 cơ quan có cạnh, 6.904 cặp, 45 thành phần, lớn nhất 1.168 cơ quan. Alibaba Group (China) và Tsinghua University có 17 bài chung, tạo 108 lượt cặp tác giả. Trên trang Mạng xã hội có thể chọn một trong 10 cặp đứng đầu để mở danh sách bài. Các cặp đồng hạng được sắp tiếp theo số lượt cặp tác giả rồi mã cơ quan.

## Quy tắc dựng cạnh và truy nguyên

[Dựng lại](../src/research_atlas/social.py) từ danh sách tác giả theo bài, tổ chức trên từng lượt ký, 2.106 sự kiện trích dẫn nội bộ và [cây tổ chức](../data/social/registry.json). Giữ nguyên trọng số mạng đồng tác giả nền. Tính riêng 11 quan hệ dưới đây, mỗi cạnh có `paper_ids`. Các quan hệ đối xứng lưu một chiều theo ID để tránh nhân đôi. Cạnh tác giả đầu đến tác giả cuối và đơn vị con đến đơn vị cha giữ hướng.

| Quan hệ | Cạnh | Điều kiện và bằng chứng |
| --- | ---: | --- |
| FIRST_WITH_LAST | 2.795 | Đúng thứ tự ký đầu và cuối trên bài có 2–50 tác giả. Không suy ra vai trò hướng dẫn. |
| FREQUENT_COAUTHOR | 598 | Ít nhất 3 bài chung trong ít nhất 2 năm. Neo4j đối chiếu đúng cả 2.251 lượt bài của cặp. |
| CROSS_ORG_COAUTHOR | 20.047 | Hai tập cơ quan cấp cao nhất của hai tác giả cùng bài đều có dữ liệu và không giao nhau. |
| INTERNATIONAL_COAUTHOR | 9.566 | Hai tập quốc gia của cơ quan trên bài đều có dữ liệu và không giao nhau. Không suy ra quốc tịch cá nhân. |
| COLLABORATES_WITH | 6.904 | Hai cơ quan từ các cặp liên cơ quan. Trọng số là số bài riêng biệt, trường `author_events` đếm lượt cặp tác giả. |
| PART_OF | 194 | Quan hệ cha trực tiếp trên cây từ CSV gốc. Bài dẫn tới đơn vị con hoặc hậu duệ. Cây kế thừa chưa đối chiếu lại ROR trực tuyến. |
| COLLEAGUE_OF | 87.823 | Cùng cơ quan và có ít nhất một năm cùng quan sát được. Lưu `organization_id` và `overlap_years`. |
| FORMER_SAME_ORG | 281.401 | Cùng cơ quan, chưa thấy năm trùng. Dữ liệu không đủ xác nhận ai đã rời cơ quan. |
| SELF_CITES | 888 | Nút tác giả có mặt ở cả hai đầu của sự kiện bài dẫn bài khác. Mỗi tác giả một cạnh tự nối. |
| MUTUAL_CITES | 3.868 | Có sự kiện theo mỗi hướng giữa hai tác giả. Hai trường forward và reverse lưu số lượt. Khi cùng ký cả hai bài, hai hướng có thể đến từ cùng một sự kiện. |
| CO_CITED | 7.882 | Ít nhất hai bài dẫn khác nhau. Trong mỗi bài dẫn phải chỉ ra được hai công trình được dẫn khác nhau của hai tác giả. |

Trích dẫn giữ `event_ids` để tra lại cạnh `CITES` giữa hai Paper. Trong 121 sự kiện, trường tác giả ở metadata đích khác danh sách ký của bài đã ghép. Bản này dùng danh sách ký của hai bài Focus. Không kéo thêm tác giả từ các tài liệu ngoài tập. Cặp cùng cơ quan tính theo cặp tác giả và mã cơ quan, có thể có nhiều cạnh cho cùng cặp người. Dùng tập năm thực sự quan sát theo trường `year`, tránh nội suy khoảng trống từ năm đầu đến năm cuối như mã cũ. Chỉ số xu hướng theo hội nghị dùng `publication_year` riêng.

## Chuẩn hóa và giới hạn

- [Từ điển](../src/research_atlas/aliases.py) chỉ gộp theo đúng loại thực thể. 341 ID ngữ nghĩa gốc còn 325 nút qua 10 nhóm có nhiều dạng viết. Sáu biến thể GNN chung một Method. Topic cùng tên vẫn riêng. Tên quan sát, ID nguồn, đoạn trích, vị trí và mã phiếu được giữ nguyên. Đã gắn tên tra cứu bổ sung cho 12 tổ chức theo ROR, gồm MIT, NUS, UIUC và Đại học Thanh Hoa. Dùng đúng chữ hoa khi tra từ viết tắt ngắn.
- Giữ ID tác giả và các biến thể tên cũ. [28 định danh trùng](../data/social/identity_conflicts.json) gồm 15 ORCID và 13 OpenAlex được ghi để rà soát. Kết hợp cờ sẵn có, 215 tác giả và 22.712 cạnh mới có đầu mút tác giả mang cờ `identity_review_required`. Các phép chiếu bổ sung xét danh sách ký đầy đủ nên có thể có cặp nằm ngoài tập đồng tác giả đã lọc. Khi cần thống kê bảo thủ, loại cạnh gắn cờ và đối chiếu tác giả trên từng bài.
- [Kiểm ngữ nghĩa](semantic_audit.json) đối chiếu 182 câu, 160 cặp có 320 bước được hiển thị và 22 ca được tách sau [vòng chấm AI](AI_VA_BANG_CHUNG.md). [Hồi quy offline](social_regression.json) khớp 16/16 ca đoạn và multi-hop với 76 lượt kiểm cạnh. Riêng BM25 cho câu mô tả chỉ tìm đúng bài trong 6/24 câu, khớp đoạn 2/10. Chưa chạy lại Qwen trực tiếp trong đợt này. 182 cặp vẫn là dự đoán, tối đa một cặp mỗi bài. Chưa có precision hay recall độc lập từ đợt chấm đang tách riêng.
- [HTML](../data/social/html_index.json) hiện có 189 bài, 655 lượt từ khóa trên 162 bài. Thêm 5 PDF riêng. [Báo cáo bằng chứng](AI_VA_BANG_CHUNG.md) giải thích nguồn và giới hạn.

## Xu hướng và gợi ý

Trang Xu hướng dùng kiểm định Fisher hai phía trên số bài có và không gắn từng chủ đề ở hai kỳ. Hiệu chỉnh Benjamini–Hochberg riêng cho 21 chủ đề trong từng hội nghị và cặp kỳ trước khi lọc, gán p = 1 cho chủ đề vắng mặt. So sánh 2022–2023 với 2024–2025, các thay đổi đạt q ≤ 0,05 gồm

| Hội nghị | Chủ đề | Hai kỳ | Chênh lệch điểm phần trăm | q |
| --- | --- | --- | ---: | ---: |
| KDD | Large Language Models | 5/349 → 95/496 | +17,72 | 7,68 × 10⁻¹⁷ |
| KDD | Time Series Analytics | 19/349 → 60/496 | +6,65 | 0,0115 |
| IEEE BigData | Large Language Models | 13/156 → 66/220 | +21,67 | 3,64 × 10⁻⁶ |

Kết quả mô tả mẫu bài đủ điều kiện, có thể chịu ảnh hưởng từ độ phủ thu thập, các nhóm tác giả lặp lại và nhãn chủ đề phụ thuộc nhau. Không suy ra quan hệ nhân quả hay dự báo tương lai.

[Bản đồ](../data/social/topic_map.json) dùng cách triển khai FastRP cục bộ trên 15.993 nút Author, Paper, Topic và 23.507 liên kết sau khi đối xứng hóa. Chiếu thưa 512 chiều, nhân hệ số bậc mũ −0,5, khuếch tán ba bước có trọng số 1, 1 và 0,5 với seed 3155. Xếp ba gợi ý theo cosine 512 chiều và hiển thị số bài chung. UMAP chỉ dùng để vẽ vị trí. Bản đồ dùng toàn bộ các năm, tách khỏi đầu vào kiểm thử dự báo 2025.

## Tái lập từ thư mục Public

Cài phụ thuộc chính theo [README](../README.md). Dữ liệu công bố có sẵn cây tổ chức, bản đồ và chỉ mục HTML. Chỉ cần các lệnh sau để tính lại 11 loại cạnh, kiểm nguồn và nạp vào Neo4j riêng của Public.

```bash
python scripts/build_social.py
python scripts/audit_social.py
python scripts/audit_semantic.py
python scripts/load_focus3155_neo4j.py
python scripts/load_focus3155_neo4j.py --verify-only
python scripts/check_focus_queries.py
python -m pytest tests -q -p no:cacheprovider
```

Bộ nạp đối chiếu lớp ứng viên cũ trước khi chuyển đổi, kiểm lại từng cạnh mới theo thứ tự, loại, hai đầu mút và toàn bộ thuộc tính. Nạp lặp giữ nguyên số lượng. Khi nguồn đã thay đổi, hãy dựng thử vào một instance riêng. Để tái tạo các phần tùy chọn, cài `requirements-projections.txt`, chạy `python scripts/build_topic_map.py` và `python scripts/import_focus_html.py THU_MUC_HTML` với cặp tệp HTML và meta JSON từ bộ nhớ đệm. Khi cần dựng lại cây, dùng `python scripts/build_social.py --registry-source THU_MUC_CSV` với hai tệp PART_OF.csv và organizations.csv gốc.
