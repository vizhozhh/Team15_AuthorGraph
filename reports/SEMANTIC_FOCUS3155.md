# Nhận dạng thực thể và liên kết ngữ nghĩa có dẫn chứng trên Focus3155

Cập nhật ngày 16/12/2026 · Research Atlas (`scope = focus3155`)

## 1. Kết quả đạt được trên 3.155 bài báo

Toàn bộ 3.155 bài báo của `Focus3155` được quét nhận dạng thực thể khoa học (`Method`, `Task`, `Dataset`) bằng mô hình chuỗi **SciER-BIO-CRF**, sau đó sàng lọc quan hệ có câu dẫn chứng bằng **Qwen3.5-4B** cục bộ và kiểm chứng chéo qua hai lượt AI độc lập:

| Hạng mục | Kết quả đạt được |
| --- | ---: |
| Số câu huấn luyện mô hình `SciER-BIO-CRF` | 5.575 |
| Điểm NER Micro-F1 trên SciER (`dev` / `test` / `test_ood`) | **77,81% / 68,95% / 58,70%** |
| Tổng lượt thực thể CRF khớp vị trí ký tự `[start, end)` trên `Focus3155` | **26.183** (`21.015` Method · `4.012` Task · `1.156` Dataset) |
| Phân bố đầu vào sàng lọc `Qwen3.5-4B` (cặp cùng câu / một thực thể / tiêu đề) | 1.433 / 1.619 / 103 (đủ **3.155 bài**) |
| Số cặp dương tính thô do `Qwen3.5-4B` chọn ở lượt đầu | 637 |
| Số cặp sạch giữ lại sau kiểm tra ngữ cảnh và tách tiền huấn luyện | **182 cặp** trên 182 bài |
| Cơ cấu cặp quan hệ (`Method → Task` / `Method → Dataset`) | **162 / 20** |
| Chuẩn hóa bí danh thực thể (`341` ID gốc → nút chuẩn hóa) | **325 nút** (`177` Method · `120` Task · `28` Dataset) |
| Cạnh ngữ nghĩa `MENTIONS_*` nạp vào Neo4j `Focus3155` | **364 cạnh** (`182` Method · `162` Task · `20` Dataset) |
| Tỷ lệ đồng thuận 2 lượt AI độc lập / Cùng ủng hộ | **169/182 (92,86%)** / **160/182 (87,91%)**, $\kappa = \mathbf{0,545}$ |
| Tổng quy mô đồ thị Neo4j `Focus3155` | **18.119 nút · 92.883 cạnh (12 loại quan hệ)** |

Đối chiếu trực tiếp tại [manifest lớp ngữ nghĩa](../data/semantic/manifest.json), [báo cáo điểm NER](scier_ner.json), [biên bản Neo4j Focus3155](neo4j_focus3155.json) và [kết quả truy vấn Cypher](semantic_cypher.json).

[Kiểm định truy xuất tự động](semantic_audit.json) sinh 182 câu hỏi tiếng Việt từ từng cặp thực thể, xác nhận **160 đường đồng thuận** (`320` bước dẫn chứng khớp nguồn và tọa độ ký tự) và tách riêng **22 ca** chưa đủ đồng thuận theo [báo cáo chấm chéo AI](AI_VA_BANG_CHUNG.md). Các ca kiểm thử hồi quy xác nhận hệ thống từ chối đúng khi hỏi sai cặp, sai năm hoặc đánh đồng tiền huấn luyện với đánh giá thực nghiệm (ví dụ bài [TransJury](https://openalex.org/W4206174631) chỉ tiền huấn luyện `MobileNet-v2` trên `ImageNet`, nên câu hỏi *“Bài nào đánh giá MobileNet-v2 trên bộ dữ liệu ImageNet?”* trả về trạng thái thiếu bằng chứng).

## 2. Phương pháp triển khai

1. **Tập bài xử lý:** Quét đầy đủ `3.155` bài của `Focus3155` (cùng `107` bài ngoài Focus trong gói kiểm chứng bổ trợ `enrichment_300`, tổng `3.262` bài duy nhất; các bài ngoài Focus được tách riêng tại `outside_focus.jsonl` để không ảnh hưởng tới chỉ số của `Focus3155`).
2. **Nhận dạng thực thể (`SciER-BIO-CRF`):** [Script huấn luyện](../scripts/train_scier_ner.py) học trên `5.575` câu `train` của bộ dữ liệu chuẩn SciER (`data/semantic/scier_dataset.zip`, kèm giấy phép tại `scier/LICENSE` và `scier/SOURCE.md`). Mô hình sử dụng đặc trưng hình thái từ, chữ hoa/viết tắt, tiền tố/hậu tố và cửa sổ ngữ cảnh $\pm 2$ token để gắn nhãn BIO cho `Method`, `Task`, `Dataset`. Trên tập `test` trong miền, Micro-F1 đạt **0,6895** (`P = 0,7349`, `R = 0,6493`); trên tập `test_ood` khác miền, Micro-F1 đạt **0,5870** (`P = 0,7509`, `R = 0,4819`). Khi áp lên tiêu đề và tóm tắt của `3.155` bài, mô hình trích xuất `26.183` lượt thực thể kèm khoảng vị trí Unicode `[start, end)` và mã băm SHA-256 của văn bản gốc.
3. **Sàng lọc quan hệ (`Qwen3.5-4B`):** [Script trích xuất](../scripts/qwen_semantic.py) ưu tiên xét cặp thực thể đồng xuất hiện trong cùng một câu (kết hợp từ điển tên bộ dữ liệu chuẩn); nếu không có cặp cùng câu thì xét thực thể đơn hoặc tiêu đề. Toàn bộ đầu vào, mã băm lô và quyết định đều được lưu kiểm toán tại `decisions.jsonl`.
4. **Hậu lọc ngữ cảnh & phân tách vai trò dữ liệu:** [Bộ lọc ngữ nghĩa](../scripts/semantic_filters.py) loại bỏ danh từ chung, câu phủ định, danh sách liệt kê hoặc câu chỉ nhắc phương pháp đối chứng; [bước đọc kiểm toàn câu](../scripts/verify_semantic.py) kiểm tra lại toàn bộ đề xuất `Method → Dataset` để phân biệt rõ dữ liệu tiền huấn luyện với dữ liệu đánh giá. Bên cạnh 182 cặp quan hệ mới, [bộ căn chỉnh lượt nhắc](../scripts/legacy_mentions.py) lưu đối chiếu `101` lượt nhắc thực thể đơn lẻ thuộc `Focus3155` có kiểm chứng vị trí ký tự.
5. **Chuẩn hóa bí danh & neo mã bài trên đồ thị:** [Từ điển chuẩn hóa theo loại](../src/research_atlas/aliases.py) gộp các biến thể viết tắt đồng nghĩa trong cùng loại thực thể (`341` ID gốc → `325` nút chuẩn qua `10` nhóm đồng nghĩa, chẳng hạn 6 cách viết của `GNN` về `Graph Neural Networks`, đồng thời giữ tách biệt nhãn khác loại). Trong Neo4j và bộ truy vấn cục bộ, đường đi 2 bước `Method ← Paper → Task/Dataset` luôn khóa chung `paper_id` theo [mẫu Cypher](../neo4j/queries_semantic.cypher), ngăn chặn tuyệt đối lỗi nối phương pháp của bài này với bộ dữ liệu của bài khác.

## 3. Tái lập và kiểm chứng

Để dựng lại lớp xuất ngữ nghĩa từ kết quả đã lưu và chạy kiểm định toàn vẹn mã băm, tọa độ ký tự cùng bộ test tự động:

```bash
python scripts/build_semantic.py
python scripts/audit_semantic.py
python -m pytest tests -q -p no:cacheprovider
```

Nếu muốn huấn luyện lại mô hình CRF và gọi lại `Qwen3.5-4B` từ đầu trên một bản sao làm việc riêng (yêu cầu Ollama đã kéo model `qwen3.5:4b`):

```bash
python -m pip install -r requirements-ner.txt
python scripts/train_scier_ner.py
python scripts/qwen_semantic.py
python scripts/verify_semantic.py
python scripts/build_semantic.py
python scripts/audit_semantic.py
```

Hướng dẫn nạp đồ thị vào Neo4j xem tại [`neo4j/README.md`](../neo4j/README.md).

## 4. Công cụ chấm mù độc lập (`review_app.py`)

Ngoài kết quả đối chiếu chéo 2 lượt AI ([`AI_VA_BANG_CHUNG.md`](AI_VA_BANG_CHUNG.md)), dự án đi kèm ứng dụng chấm mù cho người đánh giá:

```bash
streamlit run review_app.py --server.address 127.0.0.1
```

Ứng dụng ẩn toàn bộ nhãn máy và điểm độ tự tin, yêu cầu mỗi người chấm nhập mã định danh riêng kèm lý do và dẫn chứng, tự động chuyển ca bất đồng cho người phân xử thứ ba và lưu tách biệt kết quả tại `.local_review/` (đối chiếu trạng thái khởi điểm tại [`review_baseline.json`](review_baseline.json)).
