# Research Atlas — Đồ thị Tri thức Học thuật, Phân tích Mạng Xã Hội & GraphRAG

[Bộ câu hỏi mẫu Local · Global · Multi-hop](docs/CAU_HOI_MAU.md) · [Hỏi đáp ngoại tuyến](docs/OFFLINE_QA.md) · [Qwen lập kế hoạch truy vấn](docs/QWEN_PLANNER.md) · [Kiểm chứng Multi-hop](docs/MULTIHOP_TRANSFER.md) · [Định danh & Toàn văn](docs/IDENTITY_HISTORY.md) · [Cơ chế hoạt động](CACH_HOAT_DONG.md)

**Research Atlas** là hệ thống xây dựng đồ thị tri thức học thuật, phân tích mạng xã hội (SNA), kiểm định/dự báo xu hướng nghiên cứu và hỏi đáp đa bước có dẫn chứng (**GraphRAG**) trên miền **Data Mining, Data Science & Big Data** (`KDD`, `IEEE BigData`, giai đoạn `2015–2026`).

Toàn bộ hệ thống vận hành trực tiếp trên tập dữ liệu chuẩn hóa **`Focus3155` (3.155 bài báo)** có khóa mã băm SHA-256 và đồng bộ nguyên vẹn với đồ thị **Neo4j (`18.119` nút · `92.883` cạnh · `12` loại quan hệ)**. Ứng dụng chạy hoàn chỉnh ngay trên máy cá nhân mà không bắt buộc bật Neo4j hay GPU.

---

## 1. Những con số trọng tâm đạt được

| Hạng mục | Phương pháp & Phạm vi | Kết quả đạt được | Báo cáo & Minh chứng |
| --- | --- | --- | --- |
| **Kho dữ liệu lõi `Focus3155`** | Tuyển chọn bài báo hội nghị `KDD` (`1.387`), `IEEE BigData` (`536`) và bài khớp từ khóa miền trong tiêu đề (`1.232`), khóa toàn vẹn SHA-256 | **3.155 bài báo** (đỉnh năm `2024`: `521` bài), **12.817 tác giả** (`16.988` lượt ký; `10.866` người có cạnh đồng tác giả), **1.719 tổ chức**, **80 quốc gia**, **21 chủ đề** (`4.450` nhãn có tọa độ ký tự), **41.630 cạnh đồng tác giả**, **2.106 trích dẫn nội bộ** | [BAO_CAO_FOCUS3155.md](reports/BAO_CAO_FOCUS3155.md) · [manifest.json](data/focus3155/manifest.json) |
| **Đồ thị Tri thức Neo4j** | Đồng bộ đầy đủ 3 lớp thực thể & liên kết (*nền học thuật + tổ chức + ngữ nghĩa NLP*) vào scope `focus3155` | **18.119 nút** (`9` nhãn thực thể) · **92.883 cạnh** thuộc **12 loại quan hệ** (`85.421` cạnh nền + `7.098` cạnh tổ chức + `364` cạnh ngữ nghĩa `MENTIONS_*`) | [neo4j_focus3155.json](reports/neo4j_focus3155.json) · [neo4j/README.md](neo4j/README.md) |
| **Nhận dạng thực thể khoa học (NER)** | Mô hình chuỗi **SciER-BIO-CRF** huấn luyện trên `5.575` câu `SciER`, quét tiêu đề & tóm tắt toàn bộ `3.155` bài | **Micro-F1 đạt 68,95%** trên tập `test` (`P = 73,49%`, `R = 64,93%`), **77,81%** trên `dev` và **58,70%** trên `test_ood` khác miền; trích xuất **26.183 lượt thực thể** (`21.015` Method · `4.012` Task · `1.156` Dataset) khớp vị trí ký tự `[start, end)` | [scier_ner.json](reports/scier_ner.json) · [train_scier_ner.py](scripts/train_scier_ner.py) |
| **Trích xuất quan hệ ngữ nghĩa & Gộp bí danh** | Sàng lọc bằng **Qwen3.5-4B** trên đủ `3.155` bài + hậu lọc ngữ cảnh tách tiền huấn luyện khỏi đánh giá thực nghiệm + từ điển đồng nghĩa theo loại | Chọn **182 cặp quan hệ sạch có câu dẫn chứng** (`162` `Method → Task`, `20` `Method → Dataset`) từ `637` ứng viên dương tính; chuẩn hóa `341` ID gốc thành **325 nút ngữ nghĩa chuẩn** (`177` Method · `120` Task · `28` Dataset) | [SEMANTIC_FOCUS3155.md](reports/SEMANTIC_FOCUS3155.md) · [data/semantic/manifest.json](data/semantic/manifest.json) |
| **Kiểm chứng chéo 2 AI & Chấm mù** | Đối chiếu mù độc lập 2 lượt AI (A/B) kèm ứng dụng chấm mù cục bộ `review_app.py` cho người phân xử | Đồng thuận **169/182 (92,86%)**, cùng ủng hộ **160/182 cặp (87,91%)**, hệ số **Cohen's $\kappa = \mathbf{0,545}$** (`Dataset` $\kappa = 0,773$). GraphRAG chỉ khẳng định `160` cặp đồng thuận (`320` bước), tách riêng `22` ca cần rà soát | [AI_VA_BANG_CHUNG.md](reports/AI_VA_BANG_CHUNG.md) · [ai_comparison.json](reports/ai_comparison.json) |
| **Định danh ORCID, ROR v2 & Toàn văn** | Phân giải tác giả theo lượt ký, xác minh cây trực thuộc qua ROR API v2 và bóc tách HTML/PDF | Đối chiếu **16.988 lượt ký / 12.817 hồ sơ** (`8.922` nhất quán mã đôi, `11` nhóm gộp khả nghịch, `529` hồ sơ rà soát); xác nhận **191/194 (98,45%)** cạnh `PART_OF` qua ROR; **596/3.155 bài toàn văn (18,89%)** (`588` HTML + `8` PDF, `93` đoạn thân bài, **1.883 từ khóa tự khai** trên `480` bài) | [author_resolution.json](reports/author_resolution.json) · [identity_fulltext.json](reports/identity_fulltext.json) |
| **Thế giới nhỏ & PageRank 2 phép chiếu** | Kiểm định Small-World trên LCC (`4.233` nút, `20.419` cạnh / `1.188` thành phần) với 12 đồ thị ngẫu nhiên giữ bậc; PageRank $\alpha = 0,85$ | $C = 0,8741$, $L = 6,5133$, **$\sigma = \mathbf{81,63}$** ($C/C_{\text{rand}} = 143,87$; $L/L_{\text{rand}} = 1,76$). Top PageRank đồng tác giả: **Philip S. Yu** (`0,001398`, bậc `136`, `38` bài), **Hui Xiong** (`0,000928`); trích dẫn nội bộ: **Carlos Guestrin** & **Tianqi Chen** (`0,011890`), **Jure Leskovec** (`0,008975`) | [small_world.json](reports/focus3155/small_world.json) · [focus3155_pagerank.json](reports/focus3155_pagerank.json) |
| **Cộng đồng Louvain & Mạng cơ quan** | Phân cụm **Louvain có trọng số** (`seed=42`), phân rã **k-core** & mạng hợp tác tổ chức `COLLABORATES_WITH` | **1.220 cộng đồng** (`1.026` cụm $\ge 3$ tác giả), độ mô-đun **$Q = \mathbf{0,969}$**, lõi cực đại **$k = 48$**; mạng liên cơ quan gồm **1.282 tổ chức, 6.904 cặp** (Top 1: `Alibaba Group (China)` × `Tsinghua University`, `17` bài chung, `108` lượt cặp tác giả); lưu đối chiếu `421.966` cạnh của 11 quan hệ xã hội | [SOCIAL_FOCUS3155.md](reports/SOCIAL_FOCUS3155.md) · [social_focus3155.json](reports/social_focus3155.json) |
| **Kiểm định xu hướng, FastRP/UMAP & Dự báo 2025** | Kiểm định chính xác **Fisher hai phía + Benjamini–Hochberg**, nhúng **FastRP 512D + UMAP 2D** & dự báo Holdout 2025 | Xác nhận mức tăng $q \le 0,05$ kỳ `2022–2023 → 2024–2025`: **Large Language Models** tại KDD (`+17,72 đpt`, $q = 7,68 \times 10^{-17}$) & IEEE BigData (`+21,67 đpt`, $q = 3,64 \times 10^{-6}$); **Time Series Analytics** tại KDD (`+6,65 đpt`, $q = 0,0115$). Dự báo Holdout 2025 tại KDD đạt **MAE = 1,552 đpt** (Ridge thời gian) và **1,559 đpt** (Ridge tín hiệu đồ thị) | [audit_forecast_backtest.json](reports/audit_forecast_backtest.json) · [audit_forecast_graph_backtest.json](reports/audit_forecast_graph_backtest.json) |
| **Hỏi đáp GraphRAG & Chỉ mục Vector 3 tầng** | Hybrid RRF (`0,30` BM25 + `0,70` Embedding 3 tầng) + 3 chế độ trả lời (*Không dùng API*, *Local Qwen Planner*, *OpenRouter Agent `≤ 9B`*) | **21/24 Hit@1** & **24/24 Hit@4** truy xuất tiếng Việt (`15/15` đường 2–4 hop, `12/12` trích dẫn đúng chiều, `5/5` từ chối câu thiếu căn cứ); **30/30** câu lập kế hoạch Qwen (`134` đường, `440` cạnh); **55/55** câu (**120/120** nhãn bài toán) multi-hop chuyển miền; **49/54 (90,7%)** trên bộ chấm độc lập `eval_chatbot.py` (`32/32` tập `v1`) | [BAO_CAO_GRAPHRAG_QWEN.md](reports/BAO_CAO_GRAPHRAG_QWEN.md) · [QWEN_PLANNER.md](docs/QWEN_PLANNER.md) · [MULTIHOP_TRANSFER.md](docs/MULTIHOP_TRANSFER.md) |

---

## 2. Kiến trúc hệ thống & Lược đồ Đồ thị Tri thức

```text
  [1] Thu thập & Làm giàu Đa tầng                [2] Đồ thị Tri thức & Chỉ mục Vector            [3] Phân tích SNA & Ứng dụng Web
  ────────────────────────────────               ────────────────────────────────────            ────────────────────────────────
  arXiv · OpenAlex · ROR API v2                  Đồ thị Neo4j & Local Focus3155                  ┌─▶ 1. Xu hướng (Fisher + BH, FastRP/UMAP)
  + 596 bài toàn văn HTML/PDF                    (18.119 nút · 92.883 cạnh · 12 loại)            ├─▶ 2. Mạng xã hội (Small-World, PageRank,
  + 1.883 lượt từ khóa tự khai tác giả                  ├─ 7 quan hệ nền học thuật (85.421)      │      Louvain, Mạng cơ quan & Định danh)
                 │                                      ├─ 2 quan hệ tổ chức/ROR   (7.098)       ├─▶ 3. Nhóm nghiên cứu (Sơ đồ cụm & k-core)
                 ▼                                      └─ 3 quan hệ ngữ nghĩa NLP (364)         ├─▶ 4. Dự báo Holdout 2025 (Ridge & Đồ thị)
  NER SciER-BIO-CRF (26.183 thực thể)                          │                                 ├─▶ 5. Hỏi đáp GraphRAG (Local/Global/Multi-hop)
  + Qwen3.5-4B trích quan hệ (3.155 bài)         Chỉ mục Vector 3 tầng + BM25 (Hybrid RRF)       │      Offline · Ollama Qwen ≤9B · OpenRouter ≤9B
  + Kiểm chứng mù 2 lượt AI (160/182 cặp)        (3.155 bài · 7.446 đoạn · 14.969 thực thể) ─────┘      + Đồ thị con SVG tương tác & Toàn văn
                                                                                                 └─▶ 6. Trình chấm mù độc lập (review_app.py)
```

### Chi tiết 9 nhãn thực thể & 12 loại quan hệ trên Neo4j `Focus3155`

- **18.119 nút:** `Author` (`12.817`) · `Paper` (`3.155`) · `Organization` (`1.719`, gồm `1.665` cơ quan ký bài + `54` tổ chức cấp trên) · `Method` (`177`) · `Task` (`120`) · `Country` (`80`) · `Dataset` (`28`) · `Topic` (`21`) · `Venue` (`2`: `KDD`, `IEEE BigData`).
- **92.883 cạnh:**
  - **Quan hệ học thuật nền (`85.421`):** `COAUTHOR_WITH` (`41.630`) · `AUTHORED` (`16.988`) · `AFFILIATED_WITH` (`16.659`) · `HAS_TOPIC` (`4.450`) · `CITES` (`2.106`) · `PUBLISHED_IN` (`1.923`) · `BASED_IN` (`1.665`).
  - **Quan hệ liên cơ quan & phân cấp tổ chức (`7.098`):** `COLLABORATES_WITH` (`6.904`) · `PART_OF` (`194`).
  - **Quan hệ thực thể khoa học NLP (`364`):** `MENTIONS_METHOD` (`182`) · `MENTIONS_TASK` (`162`) · `MENTIONS_DATASET` (`20`) — khóa chung `paper_id` để bảo đảm đường đi 2 bước `Method ← Paper → Task/Dataset` luôn xuất phát từ cùng một công trình.

### Các gói dữ liệu đóng gói sẵn trong kho mã nguồn

| Thư mục dữ liệu | Nội dung chính | Quy mô & Mã kiểm toàn vẹn |
| --- | --- | --- |
| **`data/focus3155/`** | Bài báo, tác giả, cơ quan, lượt ký, đồng tác giả, trích dẫn nội bộ và 21 chủ đề | `3.155` bài, `12.817` tác giả, `41.630` cạnh đồng tác giả, `2.106` trích dẫn ([manifest.json](data/focus3155/manifest.json)) |
| **`data/focus3155_embeddings/`** | Chỉ mục Vector 3 tầng phục vụ tìm kiếm ngữ nghĩa & Hybrid RRF | Bài báo (`3.155 × 1.024` & `3.155 × 1.536`), phân đoạn (`7.446 × 1.536`), thực thể (`14.969 × 1.536`) |
| **`data/semantic/`** | Trọng số `scier.crfsuite`, tập huấn luyện `SciER`, thực thể & cặp quan hệ Qwen | `26.183` lượt thực thể CRF, `182` cặp quan hệ sạch, `325` nút chuẩn hóa ([manifest.json](data/semantic/manifest.json)) |
| **`data/reviewed/`** | Kết quả đối chiếu mù 2 lượt AI & đoạn trích bổ sung từ toàn văn | Phán quyết A/B trên `182` cặp (`160` đồng thuận ủng hộ) & `93` đoạn trích thân bài ([semantic_votes.json](data/reviewed/semantic_votes.json) · [review_text_audit.json](reports/review_text_audit.json)) |
| **`data/social/`** | Mạng cộng tác cơ quan, 11 quan hệ xã hội dẫn xuất, bản đồ FastRP/UMAP | `6.904` cặp cơ quan, `421.966` cạnh xã hội dẫn xuất, `topic_map.json` 512D ([manifest.json](data/social/manifest.json)) |
| **`data/verification/`** | Phân giải tác giả theo lượt ký, đối chiếu ROR API v2 & chỉ mục toàn văn | `16.988` lượt ký, `191/194` cạnh `PART_OF` khớp ROR, `596` bài HTML/PDF ([manifest.json](data/verification/manifest.json)) |

---

## 3. Ứng dụng Web 5 Trang (`app.py`) & Công cụ Chấm mù (`review_app.py`)

Ứng dụng chính `app.py` gồm **5 trang phân tích tương tác** với thanh điều hướng bên trái (hỗ trợ thu gọn/mở rộng) và bộ lọc đồng bộ theo **Hội nghị** (`KDD`, `IEEE BigData`) cùng **Hai kỳ so sánh**:

1. **Xu hướng:** Phân tích biến động tỷ trọng và số lượng bài báo giữa hai giai đoạn bằng biểu đồ thanh phân kỳ và Dumbbell; chạy kiểm định chính xác **Fisher hai phía** kèm hiệu chỉnh **Benjamini–Hochberg ($q$-value)**; trực quan hóa quỹ đạo chủ đề `2020–2025`, so sánh chéo `KDD ↔ IEEE BigData` và khám phá **bản đồ nhúng chủ đề FastRP 512 chiều + UMAP 2D** kèm 3 nút gợi ý chủ đề lân cận gần nhất.
2. **Mạng xã hội:** Bảng điều khiển toàn cảnh các chỉ số SNA (`Small-World` $\sigma = 81,63$, phân phối thành phần liên thông, **PageRank đồng tác giả** và **PageRank trích dẫn**, cộng đồng **Louvain** $Q = 0,969$, lõi **k-core** $k = 48$); bảng xếp hạng **Cộng tác liên cơ quan** (mở xem trực tiếp bài chung của Top 10 cặp tổ chức); thống kê 11 quan hệ xã hội và tra cứu **Đối chiếu định danh ORCID / ROR / Toàn văn**.
3. **Nhóm nghiên cứu:** Khám phá từng cụm cộng đồng Louvain theo hội nghị hoặc chủ đề thông qua sơ đồ mạng tương tác Altair (tô nổi hạt nhân `k-core`, độ dày cạnh theo số bài chung, phân biệt chính xác tác giả trùng tên), cho phép bấm chọn cạnh để lọc danh sách công trình chung.
4. **Dự báo:** Đánh giá thực nghiệm dự báo tỷ trọng chủ đề năm Holdout **2025** giữa hướng *Chuỗi thời gian* và *Hồi quy Ridge tín hiệu đồ thị* (kết hợp tỷ trọng trễ, mật độ đồng tác giả và xung lượng trích dẫn), hiển thị đầy đủ MAE và bảng bằng chứng theo từng chủ đề.
5. **Hỏi đáp GraphRAG:**
   - **Giải quyết mượt mà cả 3 nhóm câu hỏi học thuật** (xem thêm [`docs/CAU_HOI_MAU.md`](docs/CAU_HOI_MAU.md)):
     - *Local (1 thực thể):* Tra cứu hồ sơ tác giả (tự động khớp mờ tên gõ sai như *“Filip s yu”* → `Philip S. Yu` với `38` bài; tự gộp hồ sơ trùng ORCID như `Ji-Rong Wen` với `11` bài; yêu cầu chọn rõ khi trùng tên như `Wei Wang`), cơ quan, phương pháp hoặc bộ dữ liệu.
     - *Global (tổng hợp toàn kho):* Thống kê quy mô kho, xếp hạng chủ đề theo từng năm/hội nghị (ví dụ năm `2023` có `378` bài, dẫn đầu bởi *Deep Learning* `79`, *Representation Learning* `52`, *Recommender Systems* `48`), xếp hạng PageRank, cộng đồng Louvain và quốc gia.
     - *Multi-hop (2–4 bước qua thực thể trung gian ẩn):* Tìm đường cộng tác ngắn nhất giữa hai nhà khoa học, tìm kỹ thuật giải quyết một bài toán cụ thể (*“Với bài toán sequential decision making / node classification, các bài báo áp dụng kỹ thuật gì?”*), hoặc suy luận bắc cầu qua trích dẫn và cơ quan (*“Năm 2022, những ai viết bài trích dẫn nghiên cứu về hiểu ảnh tài liệu?”*).
   - **3 chế độ trả lời & Kiểm chứng minh bạch:** Chuyển đổi trực tiếp giữa **Không dùng API** (ngoại tuyến tức thì), **Local (Ollama)** (`Qwen3.5-4B/9B` lập kế hoạch có kiểm tra ràng buộc) và **OpenRouter (`≤ 9B`)** (tác nhân gọi `GraphTools` đa bước); quản lý nhiều phiên chat; hiển thị trích đoạn khớp tọa độ ký tự, từ khóa tự khai, nút mở toàn văn HTML/PDF và **đồ thị con SVG tương tác** (kéo thả, phóng to, kiểm tra từng cạnh).

Đi kèm ứng dụng chính là **`review_app.py`** — công cụ chấm mù độc lập chạy cục bộ (`127.0.0.1`), ẩn nhãn máy để người đánh giá thẩm định từng phiếu bằng chứng và lưu riêng kết quả tại `.local_review/`.

### Hình ảnh giao diện thực tế

| 1. Trang Xu hướng *(Fisher/BH, FastRP/UMAP & quỹ đạo)* | 2. Trang Mạng xã hội *(Small-World, PageRank & Cơ quan)* |
| :---: | :---: |
| ![Trang Xu hướng](docs/screenshots/ui_01_trends.png) | ![Trang Mạng xã hội](docs/screenshots/ui_02_network.png) |

| 3. Trang Nhóm nghiên cứu *(Cụm Louvain & k-core)* | 4. Trang Dự báo *(Holdout 2025: Chuỗi thời gian & Đồ thị)* |
| :---: | :---: |
| ![Trang Nhóm nghiên cứu](docs/screenshots/ui_03_groups.png) | ![Trang Dự báo](docs/screenshots/ui_04_forecast.png) |

| 5. Hỏi đáp GraphRAG *(3 chế độ & Kiểm chứng nguồn)* | 6. Đồ thị tri thức con SVG *(kéo thả & kiểm từng bước)* |
| :---: | :---: |
| ![Hỏi đáp GraphRAG](docs/screenshots/ui_05_graphrag.png) | ![Đồ thị tri thức SVG](docs/screenshots/ui_06_knowledge_graph.png) |

---

## 4. Hướng dẫn cài đặt & khởi chạy nhanh

### Yêu cầu môi trường
- Python **3.11+** (tương thích đầy đủ tới Python 3.14).
- Không cần GPU hay Neo4j để chạy toàn bộ 5 trang giao diện và hỏi đáp ngoại tuyến.

### Bước 1: Cài đặt thư viện và mở ứng dụng Web

```bash
git clone https://github.com/vizhozhh/Team15_AuthorGraph.git
cd Team15_AuthorGraph

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Mở ứng dụng phân tích 5 trang & GraphRAG
.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false

# (Tùy chọn) Mở công cụ chấm mù độc lập cho thành viên đánh giá
.venv/bin/python -m streamlit run review_app.py --server.address 127.0.0.1
```

*(Nếu muốn huấn luyện lại mô hình NER CRF hoặc tính lại phép chiếu UMAP/thu thập HTML-PDF từ đầu, cài thêm `requirements-ner.txt` hoặc `requirements-projections.txt`.)*

### Bước 2 (Tùy chọn): Kết nối mô hình SLM `≤ 9B` (Ollama cục bộ hoặc OpenRouter)

1. **Chạy mô hình cục bộ qua [Ollama](https://ollama.com/):**
   ```bash
   ollama pull qwen3.5:4b
   ollama pull qwen3-embedding:0.6b
   ```
2. **Hoặc dùng tác nhân đa bước `≤ 9B` qua OpenRouter:** Sao chép `cp -n .env.example .env`, khai báo `OPENROUTER_API_KEY` rồi chọn chế độ **OpenRouter** trong phần **Cài đặt chatbot** (hệ thống tự động xác minh và chỉ cho phép các mô hình có tổng tham số `≤ 9B`).

### Bước 3 (Tùy chọn): Hỏi đáp nhanh trên CLI & Dựng kho Neo4j `Focus3155`

```bash
# Hỏi đáp nhanh từ dòng lệnh (ngoại tuyến hoặc kết hợp Qwen cục bộ)
.venv/bin/python scripts/chat_v2.py "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?" --bm25
.venv/bin/python scripts/chat_v2.py "Bài nào dùng UltraSTF trên bộ dữ liệu LargeST?" --bm25
.venv/bin/python scripts/chat_v2.py "Làm sao để phát hiện gian lận trên đồ thị?" --qwen

# Khởi chạy và nạp đồ thị Neo4j Focus3155 (18.119 nút · 92.883 cạnh · 12 quan hệ)
cp -n .env.example .env   # Cấu hình NEO4J_PASSWORD và cổng kết nối
docker compose up -d neo4j
.venv/bin/python scripts/load_focus3155_neo4j.py
.venv/bin/python scripts/load_focus3155_neo4j.py --verify-only
.venv/bin/python scripts/check_focus_queries.py
```

Chi tiết cấu hình Neo4j và bộ truy vấn Cypher mẫu xem tại [`neo4j/README.md`](neo4j/README.md), [`queries_semantic.cypher`](neo4j/queries_semantic.cypher), [`queries_social.cypher`](neo4j/queries_social.cypher) và [`queries_identity.cypher`](neo4j/queries_identity.cypher).

---

## 5. Kiểm thử & Tái lập thực nghiệm

```bash
# 1. Chạy toàn bộ bộ kiểm thử tự động pytest (vệ sinh bảo mật, SNA, NER/Semantic, Planner, Multi-hop, Agent & UI)
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider

# 2. Kiểm định toàn vẹn lớp ngữ nghĩa, mạng xã hội, PageRank và đường đi đa bước
.venv/bin/python scripts/audit_semantic.py
.venv/bin/python scripts/audit_social.py
.venv/bin/python scripts/run_pagerank_focus3155.py --verify
.venv/bin/python scripts/audit_task_paths.py
.venv/bin/python scripts/audit_qwen_plans.py --replay evaluation/vi_planner_results.json

# 3. Chấm điểm chatbot tự động trên bộ đáp án chuẩn tính độc lập từ dữ liệu thô
.venv/bin/python scripts/eval_chatbot.py --offline-only

# 4. Chạy biên bản kiểm định phát hành tổng hợp (thêm --live nếu đang bật Ollama cục bộ)
.venv/bin/python scripts/audit_all_public.py
```

Biên bản kiểm định chi tiết lưu tại: [`release_audit.json`](reports/release_audit.json) · [`audit_validation.json`](reports/audit_validation.json) · [`semantic_audit.json`](reports/semantic_audit.json) · [`social_regression.json`](reports/social_regression.json).

---

## 6. Cấu trúc thư mục dự án

```text
.
├── app.py                         # Ứng dụng Streamlit 5 trang (Xu hướng, Mạng xã hội, Nhóm, Dự báo, GraphRAG)
├── review_app.py                  # Ứng dụng Streamlit chấm mù độc lập cho người đánh giá (.local_review/)
├── CACH_HOAT_DONG.md              # Tài liệu giải thích chi tiết luồng dữ liệu, thuật toán và kiến trúc
├── requirements.txt               # Thư viện Python chính (gọn nhẹ, chạy ngay không cần PyTorch)
├── requirements-ner.txt           # Thư viện mở rộng khi huấn luyện lại mô hình NER SciER-BIO-CRF
├── requirements-projections.txt   # Thư viện mở rộng khi tính lại bản đồ UMAP / xử lý HTML-PDF
├── docker-compose.yml             # Cấu hình container Neo4j cục bộ kèm plugin GDS
├── .env.example                   # Mẫu cấu hình biến môi trường (Neo4j & OpenRouter tùy chọn)
├── src/research_atlas/
│   ├── chat.py & chat_sessions.py # Điều phối hội thoại GraphRAG Việt/Anh, tra ORCID/OpenAlex & quản lý phiên
│   ├── offline.py & task_paths.py # Hỏi đáp ngoại tuyến xác định, khớp mờ tên tác giả & duyệt đường Multi-hop
│   ├── planner.py                 # Bộ lập kế hoạch truy vấn Qwen có kiểm tra ràng buộc kiểu nút & năm/hội nghị
│   ├── agent.py & graph_tools.py  # Tác nhân suy luận đa bước gọi công cụ đồ thị cho mô hình SLM <= 9B
│   ├── answering.py & slm.py      # Tổng hợp câu trả lời có khóa bằng chứng & danh sách mô hình <= 9B
│   ├── embedder.py, dense.py, chunk_index.py, entity_index.py, lexical.py # Vector 3 tầng, BM25 & Hybrid RRF
│   ├── semantic.py & aliases.py   # Truy vấn ngữ nghĩa 2 bước khóa paper_id & từ điển gộp bí danh theo loại/ROR
│   ├── social.py & social_neo4j.py# Mạng cộng tác cơ quan, 11 quan hệ xã hội dẫn xuất & bộ nạp Neo4j
│   ├── review.py & reviewed.py    # Quản lý phiếu chấm mù, đồng thuận 2 AI & tọa độ đoạn trích thân bài
│   ├── verification.py            # Phân giải định danh theo lượt ký, đối chiếu ROR v2 & chỉ mục 596 bài toàn văn
│   ├── evidence_graph.py          # Dựng đồ thị con kiểm chứng & giao diện SVG tương tác (assets/)
│   ├── insights.py & trends_ui.py # Phân tích xu hướng 2 kỳ, kiểm định Fisher + BH & bản đồ FastRP/UMAP
│   ├── network_overview.py, network_ui.py, pagerank.py, small_world.py # Chỉ số SNA, PageRank & Small-World
│   ├── community_map.py, dashboard.py, group_dialogue.py, collaboration_profile.py # Cụm nhóm nghiên cứu
│   └── forecast.py & graph_forecast.py # Mô hình dự báo tỷ trọng chủ đề Holdout 2025
├── data/
│   ├── focus3155/                 # Đồ thị lõi 3.155 bài báo, tác giả, tổ chức, chủ đề & trích dẫn (khóa SHA-256)
│   ├── focus3155_embeddings/      # Chỉ mục Vector 3 tầng (.npz): bài báo (3.155), đoạn (7.446), thực thể (14.969)
│   ├── semantic/                  # Mô hình scier.crfsuite, tập SciER, 26.183 thực thể & 182 cặp quan hệ Qwen
│   ├── reviewed/                  # Kết quả đồng thuận 2 lượt AI (160/182) & 93 đoạn trích thân bài
│   ├── social/                    # Mạng cơ quan (6.904 cặp), 11 quan hệ xã hội, cây tổ chức & topic_map.json
│   ├── verification/              # Phân giải 12.817 tác giả, xác minh ROR v2 & chỉ mục 596 bài toàn văn
│   └── enrichment_300/            # Tập dữ liệu bổ trợ kiểm chứng trích xuất thực thể
├── crawl/                         # Pipeline thu thập arXiv, OpenAlex, HTML/TEI, chuẩn hóa định danh & tạo cạnh
├── neo4j/                         # Hướng dẫn dựng Neo4j Focus3155 & bộ truy vấn Cypher mẫu
├── evaluation/                    # Bộ câu hỏi đánh giá khóa SHA-256 & gói phiếu chấm mù vòng 1–2
├── scripts/                       # Toàn bộ script huấn luyện NER, trích xuất, nạp Neo4j, chấm điểm & kiểm định
├── docs/                          # Hướng dẫn câu hỏi mẫu, Offline QA, Qwen Planner, Multi-hop & ảnh giao diện
├── reports/                       # Báo cáo kỹ thuật chuyên sâu (.md) & biên bản kiểm chứng định lượng (.json)
└── tests/                         # Bộ kiểm thử tự động pytest toàn diện
```
