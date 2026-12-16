# Research Atlas — Cơ chế Hoạt động & Kiến trúc Chi tiết

Tài liệu kỹ thuật này giải thích chi tiết luồng dữ liệu, thuật toán phân tích mạng xã hội, cơ chế trích xuất ngữ nghĩa và kiến trúc hỏi đáp đa bước **GraphRAG** của hệ thống **Research Atlas** trên tập dữ liệu **`Focus3155` (3.155 bài báo)**.

## 1. Mục tiêu bài toán

Hệ thống xây dựng đồ thị tri thức học thuật trên miền **Data Mining, Data Science & Big Data** (`KDD`, `IEEE BigData`, giai đoạn `2015–2026`), giải quyết trọn vẹn 4 nhóm nhiệm vụ:

1. **Chuẩn hóa đồ thị tri thức đa thực thể:** Kết nối bài báo, tác giả (phân giải theo lượt ký ORCID/OpenAlex), tổ chức & cây trực thuộc (xác minh qua ROR v2), quốc gia, hội nghị, chủ đề kiểm soát và các thực thể khoa học (`Method`, `Task`, `Dataset`) kèm vị trí ký tự dẫn chứng.
2. **Phân tích mạng xã hội học thuật (SNA):** Kiểm định cấu trúc thế giới nhỏ (Small-World), xếp hạng ảnh hưởng bằng PageRank 2 phép chiếu (đồng tác giả & trích dẫn), phân cụm cộng đồng Louvain, lõi `k-core` và mạng cộng tác liên cơ quan.
3. **Phân tích & dự báo xu hướng nghiên cứu:** Kiểm định biến động chủ đề bằng Fisher hai phía + hiệu chỉnh Benjamini–Hochberg, bản đồ nhúng đồ thị FastRP 512 chiều + UMAP 2D và dự báo tỷ trọng chủ đề năm Holdout 2025.
4. **Hỏi đáp đa bước có dẫn chứng (GraphRAG):** Giải quyết cả 3 dạng câu hỏi (*Local*, *Global*, *Multi-hop 2–4 bước qua nút trung gian ẩn*) bằng chỉ mục Vector 3 tầng + BM25 kết hợp bộ lập kế hoạch/tác nhân SLM `≤ 9B` hoặc chế độ ngoại tuyến xác định.

## 2. Luồng dữ liệu tổng thể

```text
arXiv / OpenAlex / ROR API v2 / Toàn văn HTML-PDF (596 bài, 1.883 lượt từ khóa tác giả)
        │
        ├─► data/focus3155/            3.155 bài · 12.817 tác giả · 1.665 cơ quan trên bài · 21 chủ đề
        │                              41.630 cạnh đồng tác giả · 2.106 trích dẫn nội bộ (khóa SHA-256)
        ├─► data/semantic/             SciER-BIO-CRF (F1 68,95%, 26.183 thực thể) + Qwen3.5-4B (182 cặp, 325 nút)
        ├─► data/reviewed/             Đối chiếu mù 2 lượt AI (92,86% đồng thuận, 160/182 cặp cùng ủng hộ) + 93 đoạn thân bài
        ├─► data/social/               Mạng cơ quan (1.282 tổ chức, 6.904 cặp), 54 tổ chức cấp trên, topic_map FastRP/UMAP
        ├─► data/verification/         Đối chiếu 16.988 lượt ký, 191/194 cạnh PART_OF khớp ROR & chỉ mục 596 bài toàn văn
        └─► data/focus3155_embeddings/ Chỉ mục Vector 3 tầng: Bài báo (3.155) · Phân đoạn (7.446) · Thực thể (14.969)
                │
                ├──► Kho đồ thị Neo4j Focus3155 (18.119 nút · 92.883 cạnh · 12 loại quan hệ)
                └──► FocusCorpus cục bộ (chạy trực tiếp không bắt buộc bật Neo4j hay GPU)
                        ├─► Phân tích & Dự báo: pagerank.py · small_world.py · insights.py · forecast.py · graph_forecast.py
                        ├─► Hỏi đáp GraphRAG:   offline.py · planner.py · task_paths.py · agent.py · graph_tools.py · chat.py
                        └─► Giao diện Web:      app.py (5 trang tương tác + đồ thị SVG) & review_app.py (chấm mù độc lập)
```

## 3. Cấu trúc các gói dữ liệu đã khóa SHA-256

### 3.1. Tập lõi `data/focus3155/`
Toàn bộ `3.155` bài báo đều có tóm tắt (abstract) và mã định danh truy ngược nguồn:
- **`1.923` bài hội nghị chuẩn:** `1.387` bài tại **KDD** và `536` bài tại **IEEE BigData**.
- **`1.232` bài khớp từ khóa miền trực tiếp trong tiêu đề:** `data-mining`, `big-data`, `data-science`, `knowledge-discovery`.
- **`21` chủ đề kiểm soát (`paper_topics.jsonl`):** `4.450` nhãn chủ đề kèm trích đoạn nguyên văn (`quote`) và tọa độ ký tự `[start, end)`. Các chủ đề lớn nhất gồm *Big Data Analytics* (`717` bài), *Deep Learning* (`599`), *Data Science* (`385`), *Representation Learning* (`384`), *Large Language Models* (`372`) và *Recommender Systems* (`345`).
- Các trang **Xu hướng** và **Dự báo** tính tỷ trọng chuyên biệt trên `1.923` bài có nhãn hội nghị (`KDD`, `IEEE BigData`), trong khi **Mạng xã hội**, **Nhóm nghiên cứu** và **Hỏi đáp GraphRAG** khai thác toàn bộ `3.155` bài.

### 3.2. Lớp ngữ nghĩa NLP (`data/semantic/` & `data/reviewed/`)
- **NER `SciER-BIO-CRF`:** Huấn luyện trên `5.575` câu `SciER` (`scier.crfsuite`), đạt Micro-F1 **68,95%** trên tập test trong miền (`77,81%` trên dev, `58,70%` trên test khác miền), trích xuất **26.183 lượt thực thể** (`21.015` `Method`, `4.012` `Task`, `1.156` `Dataset`) trên `3.155` bài.
- **Trích xuất quan hệ `Qwen3.5-4B` & Gộp bí danh:** Quét toàn bộ `3.155` bài, lọc ngữ cảnh tách tiền huấn luyện khỏi đánh giá thực nghiệm, thu được **182 cặp quan hệ có câu dẫn chứng** (`162` `Method → Task`, `20` `Method → Dataset`), gộp `341` ID gốc thành **325 nút chuẩn** (`177` `Method`, `120` `Task`, `28` `Dataset`).
- **Đối chiếu mù 2 lượt AI:** Đạt đồng thuận **169/182 (92,86%)**, cùng ủng hộ **160/182 cặp (87,91%)**, Cohen's $\kappa = 0,545$. GraphRAG chỉ khẳng định `160` cặp đồng thuận và giữ riêng `22` ca cần rà soát. Xem chi tiết tại [`reports/SEMANTIC_FOCUS3155.md`](reports/SEMANTIC_FOCUS3155.md) và [`reports/AI_VA_BANG_CHUNG.md`](reports/AI_VA_BANG_CHUNG.md).

### 3.3. Lớp quan hệ xã hội, định danh & toàn văn (`data/social/` & `data/verification/`)
- **Mạng cơ quan & 11 quan hệ xã hội:** Tính trực tiếp từ danh sách ký bài, trích dẫn nội bộ và cây tổ chức với `paper_ids` trên từng cạnh (`421.966` cạnh xã hội dẫn xuất; Neo4j nạp trực tiếp `6.904` cạnh `COLLABORATES_WITH` giữa `1.282` cơ quan và `194` cạnh `PART_OF`). Xem [`reports/SOCIAL_FOCUS3155.md`](reports/SOCIAL_FOCUS3155.md).
- **Định danh & Toàn văn:** Đối chiếu `16.988` lượt ký của `12.817` hồ sơ tác giả (`11` nhóm gộp khả nghịch qua ORCID/OpenAlex, `529` hồ sơ gắn cờ rà soát), xác minh `191/194` cạnh `PART_OF` qua ROR API v2 và lập chỉ mục **596/3.155 bài toàn văn (18,89%)** (`588` HTML + `8` PDF, `1.883` lượt từ khóa tự khai trên `480` bài). Xem [`docs/IDENTITY_HISTORY.md`](docs/IDENTITY_HISTORY.md).

### 3.4. Chỉ mục Vector 3 tầng (`data/focus3155_embeddings/`)
- **Tầng bài báo:** `index.npz` (`3.155 × 1.024` chiều với `qwen3-embedding:0.6b`) và `index_api.openai.com-text-embedding-3-small-1536.npz` (`3.155 × 1.536` chiều).
- **Tầng phân đoạn văn bản (`chunk_index.py`):** `chunks_index_...npz` (`7.446 × 1.536` chiều) lưu từng phân đoạn tiêu đề/tóm tắt để truy xuất đoạn dẫn chứng chính xác.
- **Tầng thực thể (`entity_index.py`):** `entities_index_...npz` (`14.969 × 1.536` chiều) hỗ trợ khớp ngữ nghĩa tên tác giả, tổ chức, chủ đề và thực thể khoa học.
- Hợp nhất xếp hạng với BM25 qua **Reciprocal Rank Fusion (RRF, $k = 60$)** theo trọng số `0,30` BM25 + `0,70` Embedding.

## 4. Thuật toán trên 5 trang ứng dụng (`app.py`)

1. **Trang Xu hướng (`trends_ui.py`, `insights.py`):**
   - So sánh tỷ trọng chủ đề giữa kỳ nền `(end−3, end−2)` và kỳ gần đây `(end−1, end)` theo độ lệch điểm phần trăm (đpt).
   - Áp dụng kiểm định chính xác **Fisher hai phía** kèm hiệu chỉnh FDR **Benjamini–Hochberg ($q$-value)** trên đủ 21 chủ đề trước khi lọc.
   - Hiển thị bản đồ nhúng chủ đề từ **FastRP 512 chiều** (`seed=3155` trên `15.993` nút `Author–Paper–Topic`, `23.507` liên kết) chiếu xuống 2D bằng **UMAP**, gợi ý 3 chủ đề gần nhất theo cosine 512D.
2. **Trang Mạng xã hội (`network_ui.py`, `pagerank.py`, `small_world.py`):**
   - **Thế giới nhỏ:** Đo chính xác trên thành phần liên thông lớn nhất (`4.233` nút, `20.419` cạnh trên `1.188` thành phần) đối chứng với `12` đồ thị ngẫu nhiên hoán đổi cạnh bảo toàn bậc ($C = 0,8741$, $L = 6,5133$, $\sigma = 81,63$), kèm kiểm định độ nhạy cấu trúc nhóm viết bài (`team_null.json`).
   - **PageRank ($\alpha = 0,85$):** Tính song song trên đồ thị đồng tác giả vô hướng có trọng số (`10.866` nút, `41.630` cạnh) và đồ thị trích dẫn tác giả có hướng `citing → cited` (`5.971` nút, `65.197` cạnh từ `2.106` trích dẫn nội bộ, loại tự trích dẫn).
   - **Mạng cơ quan & Bảng định danh:** Tra cứu Top cặp tổ chức cộng tác (`Alibaba Group (China)` × `Tsinghua University` dẫn đầu với `17` bài chung), mở bài báo chung trực tiếp và kiểm tra hồ sơ ORCID/ROR/toàn văn.
3. **Trang Nhóm nghiên cứu (`dashboard.py`, `community_map.py`):**
   - Phát hiện cộng đồng bằng **Louvain có trọng số** (`seed=42`, toàn mạng có `1.220` cộng đồng, $Q = 0,969$, lõi cực đại $k = 48$), vẽ sơ đồ cộng đồng tương tác Altair tô nổi hạt nhân `k-core` và lọc bài chung theo từng cạnh.
4. **Trang Dự báo (`forecast.py`, `graph_forecast.py`):**
   - Giữ năm **2025** làm tập kiểm độc lập (huấn luyện `2020–2024`), đối sánh mô hình chuỗi thời gian (chọn phương pháp tối ưu MAE trên `2023–2024`) với mô hình hồi quy **Ridge tín hiệu đồ thị** (kết hợp biến động tỷ trọng trễ, mật độ đồng tác giả và xung lượng trích dẫn mà không rò rỉ dữ liệu tương lai).
5. **Trang Hỏi đáp GraphRAG (`chat.py`, `offline.py`, `planner.py`, `task_paths.py`, `agent.py`):**
   - **Nguyên tắc cốt lõi:** Mô hình ngôn ngữ không tự bịa số liệu hay tên thực thể; mọi kết luận đều truy xuất từ cạnh đồ thị đã xác minh kèm mã bài `[S1]…[Sn]`, tọa độ trích đoạn và **đồ thị con SVG tương tác** (`evidence_graph.py`).
   - **3 chế độ vận hành linh hoạt:**
     - **Không dùng API (`offline.py`, `task_paths.py`):** Chạy tức thì hoàn toàn ngoại tuyến; hỗ trợ khớp mờ tên tác giả (ví dụ *“Filip s yu”* → `Philip S. Yu`, gộp bài trùng ORCID của `Ji-Rong Wen`), thống kê toàn kho theo năm/hội nghị/chủ đề và duyệt đường đa bước `Task ↔ Paper ↔ Method / Author / Organization / Citation` ([`docs/OFFLINE_QA.md`](docs/OFFLINE_QA.md), [`docs/MULTIHOP_TRANSFER.md`](docs/MULTIHOP_TRANSFER.md)).
     - **Local qua Ollama (`planner.py`, `answering.py`):** Dùng `Qwen3.5-4B` / `9B` lập kế hoạch truy vấn JSON có bộ kiểm tra ràng buộc kiểu nút và vị trí lọc năm/hội nghị, tự động sửa hoặc chuyển dự phòng an toàn ([`docs/QWEN_PLANNER.md`](docs/QWEN_PLANNER.md)).
     - **OpenRouter `≤ 9B` (`agent.py`, `graph_tools.py`):** Tác nhân suy luận đa bước gọi công cụ đồ thị (`GraphTools`) và chỉ mục Vector 3 tầng cho các truy vấn tổng hợp phức tạp, khóa chặt danh sách chỉ cho phép mô hình có tổng tham số `≤ 9B`.

## 5. Lưu ý phương pháp luận khi đọc số liệu

1. **Tách biệt phạm vi hội nghị và toàn kho:** Các thống kê xu hướng/dự báo theo hội nghị chỉ tính trên `1.923` bài có nhãn `KDD` hoặc `IEEE BigData`; `1.232` bài tuyển chọn theo từ khóa tiêu đề đóng góp vào đồ thị đồng tác giả, trích dẫn, thực thể NLP và hỏi đáp GraphRAG.
2. **Phân tầng độ tin cậy ngữ nghĩa:** Các cạnh `MENTIONS_*` là ứng viên trích xuất tự động; chatbot chỉ khẳng định `160/182` cặp được cả hai lượt AI độc lập cùng ủng hộ và luôn hiển thị trích đoạn gốc để người dùng đối chiếu.
3. **Phạm vi trích dẫn và thế giới nhỏ:** PageRank trích dẫn phản ánh ảnh hưởng *nội bộ* trên `2.106` sự kiện trích dẫn giữa các bài trong `Focus3155`; khoảng cách trung bình $L = 6,5133$ tính trên thành phần liên thông lớn nhất (`4.233/10.866` tác giả có cạnh).

## 6. Lệnh chạy và kiểm định nhanh

```bash
# Khởi chạy ứng dụng chính
.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false

# Chạy toàn bộ bộ kiểm thử pytest và kiểm định phát hành
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider
.venv/bin/python scripts/audit_all_public.py
```
