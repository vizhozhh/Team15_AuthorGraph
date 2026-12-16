# Research Atlas — Phân tích Mạng Xã Hội Học Thuật & GraphRAG

[Qwen lập kế hoạch truy xuất và so sánh 30 câu tiếng Việt](docs/QWEN_PLANNER.md)

[Chạy demo không dùng API và kiểm câu hỏi mẫu](docs/OFFLINE_QA.md) · [Định danh, quan hệ lịch sử và toàn văn](docs/IDENTITY_HISTORY.md) · [Kiểm chứng multi-hop trên câu hỏi mới](docs/MULTIHOP_TRANSFER.md)

Hệ thống xây dựng đồ thị tri thức học thuật, phân tích mạng xã hội (SNA), kiểm định/dự báo xu hướng chủ đề và hỏi đáp đa bước có dẫn chứng (**GraphRAG**) trên miền *Data Mining, Data Science & Big Data* (`KDD`, `IEEE BigData`). Toàn bộ giao diện ứng dụng chạy trực tiếp trên tập dữ liệu lõi **`Focus3155` (3.155 bài báo)** đã khóa mã băm SHA-256, đồng thời đồng bộ nguyên vẹn với kho **Neo4j Focus3155 (`18.119` nút · `92.883` cạnh · `12` loại quan hệ)** mà không bắt buộc có GPU hay Neo4j khi chạy ngoại tuyến.

---

## 1. Tổng quan các hạng mục nâng cấp & hoàn thiện mới

Đối chiếu với trạng thái trước khi mở rộng, phiên bản hiện tại đã bổ sung trọn vẹn các lớp trích xuất ngữ nghĩa, quan hệ xã hội, kiểm định thống kê, nhúng đồ thị, đối chiếu định danh và toàn văn có kiểm chứng:

| Hạng mục nâng cấp | Trạng thái & Phương pháp triển khai | Kết quả đã kiểm chứng trên `Focus3155` | Tài liệu & Mã nguồn |
| --- | --- | --- | --- |
| **1. Đưa cạnh NLP vào đồ thị Neo4j** | Nạp thực thể chuẩn hóa (`Method`, `Task`, `Dataset`) và đường hai bước khóa theo `paper_id` vào Neo4j (`scope = focus3155`) | **325 nút ngữ nghĩa**, **364 cạnh `MENTIONS_*`** (`182` phương pháp + `162` bài toán + `20` bộ dữ liệu, ứng viên do máy trích xuất, chưa duyệt; các cạnh `CANDIDATE_*` đã bỏ khỏi Neo4j); tổng đồ thị đạt **18.119 nút, 92.883 cạnh (12 loại)** | [SEMANTIC_FOCUS3155.md](reports/SEMANTIC_FOCUS3155.md) · [neo4j_focus3155.json](reports/neo4j_focus3155.json) · [queries_semantic.cypher](neo4j/queries_semantic.cypher) |
| **2. Trích xuất trên toàn bộ 3.155 bài** | Quét đủ `3.155` bài Focus (hợp `3.262` bài với tập 300) bằng CRF + `Qwen3.5-4B` cục bộ + bộ lọc tách tiền huấn luyện khỏi đánh giá | `1.433` bài xét cặp cùng câu, `1.619` bài xét thực thể đơn, `103` bài sàng lọc tiêu đề; chọn `637` cặp thô và giữ **182 cặp sạch có câu dẫn chứng** (`162` Task, `20` Dataset) | [data/semantic/manifest.json](data/semantic/manifest.json) · [qwen_semantic.py](scripts/qwen_semantic.py) · [semantic_filters.py](scripts/semantic_filters.py) |
| **3. Đối chiếu chấm mù 2 AI & công cụ chấm người** | Ghép 2 lượt chấm mù độc lập A/B trên `1.282` phiếu; tách ứng dụng chấm mù cho người và đóng gói vòng 2 (`922` phiếu/gói) | Đồng thuận **169/182 (92,86%)**, cùng ủng hộ **160/182 cặp (87,91%)**, Cohen's $\kappa = \mathbf{0,545}$ (Dataset $\kappa = 0,773$). GraphRAG chỉ khẳng định 160 cặp đồng thuận, tách 22 ca cần rà soát *(chưa thay nhãn người độc lập)* | [AI_VA_BANG_CHUNG.md](reports/AI_VA_BANG_CHUNG.md) · [DOI_CHIEU_VA_CHAM_AI.md](reports/DOI_CHIEU_VA_CHAM_AI.md) · [review_app.py](review_app.py) |
| **4. Từ điển gộp alias theo loại & định danh ROR/ORCID** | Chuẩn hóa đồng nghĩa theo đúng loại thực thể (`aliases.py`), đối chiếu cây trực thuộc qua ROR API v2 và phân giải tác giả theo từng lượt ký | Gộp `341` ID gốc còn **325 nút** qua `10` nhóm (6 cách viết `GNN` → `Graph Neural Networks`, tách `QA` theo loại); thêm bí danh ROR cho **12 tổ chức**; ROR xác nhận **191/194** cạnh `PART_OF`; phân giải **12.817 tác giả / 16.988 lượt ký** (`11` nhóm gộp khả nghịch, `529` hồ sơ gắn cờ rà soát) | [aliases.py](src/research_atlas/aliases.py) · [author_resolution.json](reports/author_resolution.json) · [ror.json](data/verification/ror.json) |
| **5. Nhận dạng thực thể (NER) bằng mô hình học máy** | Huấn luyện mô hình chuỗi **BIO-CRF** trên `5.575` câu `SciER` (`scier.crfsuite`) thay vì chỉ dùng luật từ khóa | Micro-F1 đạt **0,6895** (test trong miền) và **0,5870** (test khác miền); nhận diện **26.183 lượt thực thể** khớp chính xác vị trí ký tự `[start, end)` trên Focus3155 | [train_scier_ner.py](scripts/train_scier_ner.py) · [scier_ner.json](reports/scier_ner.json) |
| **6. FastRP, UMAP & gợi ý chủ đề lân cận** | Nhúng đồ thị đa bên `Author–Paper–Topic` (`15.993` nút, `23.507` liên kết) bằng **FastRP 512 chiều** (`seed=3155`) và chiếu 2D bằng **UMAP** | Tích hợp bản đồ chủ đề tương tác và **3 nút gợi ý chủ đề gần nhất** theo độ tương đồng cosine 512 chiều kèm số bài chung ngay trên trang *Xu hướng* | [build_topic_map.py](scripts/build_topic_map.py) · [topic_map.json](data/social/topic_map.json) |
| **7. Kiểm định thống kê xu hướng (Fisher + BH)** | Kiểm định chính xác **Fisher hai phía** kèm hiệu chỉnh FDR **Benjamini–Hochberg** trên đủ 21 chủ đề của từng hội nghị & cặp kỳ | Xác nhận mức tăng đạt $q \le 0,05$ kỳ `2022–2023 → 2024–2025`: **Large Language Models** tại KDD (`+17,72 đpt`, $q = 7,68 \times 10^{-17}$) & IEEE BigData (`+21,67 đpt`, $q = 3,64 \times 10^{-6}$); **Time Series Analytics** tại KDD (`+6,65 đpt`, $q = 0,0115$) | [SOCIAL_FOCUS3155.md](reports/SOCIAL_FOCUS3155.md) · [trends_ui.py](src/research_atlas/trends_ui.py) |
| **8. Toàn văn HTML/PDF & từ khóa tự khai tác giả** | Mở rộng thu thập, đối chiếu tiêu đề/mã băm SHA-256 từ arXiv HTML/PDF & OpenAlex OA; bóc tách từ khóa tự khai và trích đoạn thân bài | **596/3.155 bài (18,89%)** có toàn văn (**588 HTML + 8 PDF**, phủ `180/182` bài có cặp ngữ nghĩa với `93` đoạn trích thân bài), **480 bài có từ khóa tác giả** (**1.883 lượt từ khóa**) và `3.120` lượt khớp tên trên header | [identity_fulltext.json](reports/identity_fulltext.json) · [fulltext_review.json](reports/fulltext_review.json) · [html_index.json](data/social/html_index.json) |
| **9. Khôi phục 11 quan hệ xã hội & mạng cơ quan** | Dựng lại từ bài nguồn, trích dẫn nội bộ và cây tổ chức với truy nguyên `paper_ids` trên từng cạnh, không nội suy khoảng trống năm | **421.966 cạnh xã hội** thuộc 11 loại trong dữ liệu gốc (Neo4j chỉ nạp `COLLABORATES_WITH` và `PART_OF`: 7.098 cạnh; 9 loại còn lại là suy diễn hoặc lát cắt, đồ thị suy luận không dùng); mạng cộng tác cơ quan gồm **1.282 cơ quan, 6.904 cặp** (mở trực tiếp bài chung của Top 10 cặp trên giao diện); phép chiếu định danh giữ ổn định **411.358/421.966** cạnh | [SOCIAL_FOCUS3155.md](reports/SOCIAL_FOCUS3155.md) · [projected_history.json](reports/projected_history.json) |

---

## 2. Kiến trúc hệ thống & Quy mô dữ liệu

```text
  [1] Dữ liệu gốc & Làm giàu đa tầng             [2] Đồ thị Tri thức & Lớp Xác minh              [3] Phân tích & Ứng dụng Web
  ──────────────────────────────────             ──────────────────────────────────              ────────────────────────────
  arXiv / HTML-PDF (596 bài) / OpenAlex / ROR ─▶ Kho nền Neo4j Base5000 (5.200 bài)           ┌─▶ 1. Xu hướng (Fisher + BH, FastRP/UMAP)
                 │                               (231.307 nút · 2.253.543 cạnh · 18 loại)     ├─▶ 2. Mạng xã hội (Small-World, PageRank,
                 ├─▶ NER BIO-CRF (SciER) +                    │                               │      Louvain, Mạng cơ quan & Định danh)
                 │   Qwen3.5-4B cục bộ (3.155 bài)            ▼                               ├─▶ 3. Nhóm nghiên cứu (Cụm Louvain & k-core)
                 │   + Chấm mù 2 lượt AI (1.282 phiếu) Đồ thị ứng dụng Focus3155 (Neo4j/Local)├─▶ 4. Dự báo Holdout 2025 (Ridge & Đồ thị)
                 ▼                                     (18.119 nút · 92.883 cạnh · 12 loại) ─┼─▶ 5. Hỏi đáp GraphRAG (1–4 hop & Ngữ nghĩa)
  Trích xuất SLM ≤ 9B trên Kaggle T4                   ├─ 7 cạnh nền (85.421)                 │      Qwen3.5-4B/9B (Ollama) / OpenRouter ≤9B
  (slm_extraction/ · Qwen/Qwen3.5-9B v26)              ├─ 3 cạnh ngữ nghĩa NLP (364)          │      + qwen3-embedding:0.6b / BM25 + SVG
                                                       └─ 2 cạnh tổ chức (7.098)              └─▶ 6. Trình chấm mù độc lập (review_app.py)
```

### Quy mô các gói dữ liệu đi kèm

| Tập dữ liệu | Vai trò | Quy mô chính | Vị trí / Tài liệu |
| --- | --- | --- | --- |
| **`data/focus3155/`** | Tập lõi cho Dashboard SNA, Dự báo & GraphRAG | **3.155 bài báo** (`1.923` bài KDD/IEEE BigData + `1.232` bài từ khóa tiêu đề), **12.817 tác giả** (`10.866` có cạnh), **41.630 cạnh đồng tác giả**, **2.106 trích dẫn nội bộ**, vector **3.155 × 1.024 chiều** | [BAO_CAO_FOCUS3155.md](reports/BAO_CAO_FOCUS3155.md) · [manifest.json](data/focus3155/manifest.json) |
| **`data/semantic/`** | Thực thể & quan hệ NLP (`Method`, `Task`, `Dataset`) | Mô hình `scier.crfsuite`, `26.183` lượt thực thể, **325 nút sau gộp bí danh**, **364 cạnh `MENTIONS_*` nạp vào Neo4j** (`182` + `162` + `20`) | [SEMANTIC_FOCUS3155.md](reports/SEMANTIC_FOCUS3155.md) · [manifest.json](data/semantic/manifest.json) |
| **`data/social/`** | 11 quan hệ xã hội, cây tổ chức, FastRP/UMAP & HTML | **421.966 cạnh xã hội** (11 loại; Neo4j nạp 7.098 cạnh của 2 loại), `54` tổ chức cấp trên, bản đồ `topic_map.json` (FastRP 512D + UMAP), chỉ mục HTML khởi điểm | [SOCIAL_FOCUS3155.md](reports/SOCIAL_FOCUS3155.md) · [queries_social.cypher](neo4j/queries_social.cypher) |
| **`data/reviewed/`** | Kết quả đối chiếu 2 lượt AI mù & ngữ cảnh thân bài | Phán quyết A/B trên **182 cặp ngữ nghĩa** (`160` cùng ủng hộ, `9` cùng bác, `13` bất đồng) và **93 đoạn trích thân bài** kèm tọa độ/anchor | [AI_VA_BANG_CHUNG.md](reports/AI_VA_BANG_CHUNG.md) · [review_text_audit.json](reports/review_text_audit.json) |
| **`data/verification/`** | Xác minh định danh lượt ký, ROR v2 & toàn văn mở rộng | Phân giải **12.817 tác giả / 16.988 lượt ký**, kiểm **194 cạnh `PART_OF`** với ROR (`191` khớp trực tiếp), **596 bài toàn văn** (`588` HTML, `8` PDF; **1.883 từ khóa** trên `480` bài) | [author_resolution.json](reports/author_resolution.json) · [identity_fulltext.json](reports/identity_fulltext.json) |
| **`data/enrichment_300/`** | Tập 300 bài đối chiếu & làm giàu thực thể ban đầu | `300` bài (`193` giao với Focus3155), `133` ứng viên quy tắc ban đầu giữ nguyên để truy nguyên lịch sử | [11_HOP_DONG_BASE5000.md](docs/11_HOP_DONG_BASE5000.md) |
| **Base5000 (Neo4j)** | Kho đồ thị tổng đầy đủ (`btl-v2-base5000-fc7d8c5f8b11`) | **5.200 bài báo**, **231.307 nút**, **2.253.543 cạnh** (`18` loại quan hệ) phục dựng từ gói nén ngoài Git | [neo4j/README.md](neo4j/README.md) · [12_DANH_GIA_BASE5000.md](docs/12_DANH_GIA_BASE5000.md) |

---

## 3. Ứng dụng Web Streamlit (`app.py`) & Trình chấm mù (`review_app.py`)

Ứng dụng chính `app.py` gồm **5 trang tương tác** trên thanh điều hướng **sidebar bên trái có nút ẩn/hiện**, đồng bộ bộ lọc **Hội nghị** (`KDD`, `IEEE BigData`) và **Hai kỳ so sánh**:

1. **Xu hướng:** So sánh biến động tỷ trọng và số bài theo hai kỳ (biểu đồ thanh phân kỳ và Dumbbell), kiểm định chính xác **Fisher hai phía** kèm hiệu chỉnh **Benjamini–Hochberg ($q$-value)** trước khi lọc, quỹ đạo từng chủ đề 2020–2025, đối chiếu chéo KDD ↔ IEEE BigData, **bản đồ nhúng chủ đề FastRP 512 chiều + UMAP** với 3 nút nhảy nhanh sang chủ đề gần nhất và bảng dẫn chứng từ khóa trong tiêu đề/tóm tắt.
2. **Mạng xã hội:** Toàn cảnh chỉ số SNA trên `focus3155` (nút, cạnh, LCC, hệ số thế giới nhỏ $\sigma$ đối chứng 12 đồ thị ngẫu nhiên bảo toàn bậc), **PageRank** theo 2 phép chiếu (*Đồng tác giả vô hướng* & *Trích dẫn có hướng*), cộng đồng **Louvain** và hạt nhân **k-core**; bảng **Cộng tác giữa các cơ quan** (`1.282` cơ quan, `6.904` cặp, chọn xem bài chung của Top 10 cặp), thống kê **11 quan hệ xã hội trong dữ liệu gốc** và mục **Đối chiếu định danh tác giả và cơ quan** (tra cứu từng lượt ký theo ORCID/OpenAlex, `529` hồ sơ cần rà soát, `191/194` cặp trực thuộc xác nhận qua ROR và `596` bài có toàn văn).
3. **Nhóm nghiên cứu:** Khám phá cụm cộng tác Louvain theo hội nghị/chủ đề với sơ đồ cộng đồng Altair dàn ngang (hào quang cam cho hạt nhân `k-core`, trọng số cạnh, tự phân biệt tác giả trùng tên theo mã thực thể), bấm cạnh để lọc bảng **Bài viết chung** và xem **Thành viên / Chủ đề / Cơ quan**.
4. **Dự báo:** Kiểm nghiệm dự báo tỷ trọng năm holdout **2025** theo hai hướng (*Tín hiệu đồ thị* và *Theo tỷ trọng*), trình bày minh bạch khi hồi quy Ridge chuỗi thời gian (`1,552 đpt`) nhỉnh hơn mô hình đồ thị (`1,559 đpt`) và mốc giữ nguyên (`1,574 đpt`) tại KDD, kèm bảng dẫn chứng đồng tác giả/trích dẫn theo từng chủ đề.
5. **Hỏi đáp GraphRAG:**
   - **Quản lý nhiều phiên hội thoại & 3 chế độ trả lời:** Lưu lịch sử phiên trò chuyện ngay dưới sidebar (tạo mới, đổi tên, xóa nội dung/phiên); chuyển đổi linh hoạt giữa **`Qwen cục bộ (Ollama)`** (`qwen3.5:4b`, `qwen3.5:9b`), **`OpenRouter (đám mây)`** (chỉ cho phép các mô hình đã xác minh tổng tham số `≤ 9B`, đọc khóa từ `.env`) và **`Chỉ dùng bằng chứng`** (offline tức thì), kết hợp 3 chế độ tìm văn bản (`Embedding`, `BM25 + Embedding`, `BM25`).
   - **Truy vấn ngữ nghĩa 2 bước, từ điển bí danh & tra cứu mã định danh:** Hỗ trợ hỏi trực tiếp quan hệ `Paper → Method → Dataset/Task` (ví dụ *“Bài nào dùng UltraSTF trên bộ dữ liệu LargeST?”*, *“GNN dùng cho bài toán gì?”*), tự gộp bí danh thực thể/cơ quan (`GNN` ↔ `Graph Neural Networks`, `MIT` ↔ `Viện Công nghệ Massachusetts`, `Đại học Thanh Hoa` ↔ `Tsinghua University`) và tra cứu chính xác theo mã **ORCID** hoặc **OpenAlex Author ID** để tách bạch hồ sơ trùng tên.
   - **Hiển thị phân tầng bằng chứng & toàn văn:** Chỉ khẳng định các cặp ngữ nghĩa được cả hai lượt AI cùng ủng hộ (`160/182`), tự động báo *Chưa đủ căn cứ* và đính kèm bài gốc với 22 ca bất đồng/bị bác (như `IVAE` – `BestBuy`); hiển thị **từ khóa tác giả**, **đoạn trích bổ sung trong thân bài**, nút **Mở toàn văn HTML/PDF** và **đồ thị con SVG tương tác** (hover, kéo thả nút, phóng to/thu nhỏ, kiểm từng cạnh).

Bên cạnh đó, **`review_app.py`** cung cấp giao diện chấm mù độc lập chạy cục bộ (`127.0.0.1`), ẩn nhãn máy để thành viên nhóm chấm độc lập và phân xử, lưu riêng tiến độ trong `.local_review/`.

### Giao diện thực tế & Đồ thị kiểm chứng

| 1. Trang Xu hướng *(Fisher/BH, FastRP/UMAP & quỹ đạo)* | 2. Trang Mạng xã hội *(Small-World, PageRank & Cơ quan)* |
| :---: | :---: |
| ![Trang Xu hướng](docs/screenshots/ui_01_trends.png) | ![Trang Mạng xã hội](docs/screenshots/ui_02_network.png) |

| 3. Trang Nhóm nghiên cứu *(Louvain & k-core)* | 4. Trang Dự báo *(Holdout 2025 & Ridge/Đồ thị)* |
| :---: | :---: |
| ![Trang Nhóm nghiên cứu](docs/screenshots/ui_03_groups.png) | ![Trang Dự báo](docs/screenshots/ui_04_forecast.png) |

| 5. Hỏi đáp GraphRAG *(SLM ≤ 9B + Kiểm chứng nguồn)* | 6. Đồ thị tri thức con SVG *(kéo thả & dẫn chứng gốc)* |
| :---: | :---: |
| ![Hỏi đáp GraphRAG](docs/screenshots/ui_05_graphrag.png) | ![Đồ thị tri thức SVG](docs/screenshots/ui_06_knowledge_graph.png) |

---

## 4. Tổng hợp kết quả kiểm chứng thực nghiệm

| Hạng mục | Phương pháp & phạm vi | Kết quả đã kiểm chứng | Báo cáo đối chiếu |
| --- | --- | --- | --- |
| **Đồ thị Neo4j Focus3155** | Nạp & kiểm toàn vẹn 3 lớp (nền + ngữ nghĩa + xã hội) kèm lớp xác minh định danh/ROR/toàn văn | **18.119 nút**, **92.883 cạnh** thuộc **12 loại** (`85.421` nền gồm `BASED_IN` và `PUBLISHED_IN` + `364` ngữ nghĩa + `7.098` tổ chức) | [neo4j_focus3155.json](reports/neo4j_focus3155.json) · [social_cypher.json](reports/social_cypher.json) |
| **Thế giới nhỏ (Small-World)** | LCC đồ thị đồng tác giả (`4.233` nút, `20.419` cạnh trên `1.188` thành phần) đối chứng 12 đồ thị ngẫu nhiên bảo toàn bậc | $C = 0,8741$, $L = 6,5133$, $\sigma = \mathbf{81,63}$ ($C/C_{\text{rand}} = 143,87$; $L/L_{\text{rand}} = 1,76$) | [small_world.json](reports/focus3155/small_world.json) |
| **PageRank đồng tác giả** | Đồ thị vô hướng có trọng số bài chung ($\alpha = 0,85$, `10.866` nút, `41.630` cạnh) | Top 3: **Philip S. Yu** (`0,001398`, deg 136), **Hui Xiong** (`0,000928`, deg 90), **Ruiming Tang** (`0,000659`, deg 65) | [focus3155_pagerank.json](reports/focus3155_pagerank.json) |
| **PageRank trích dẫn** | Đồ thị có hướng `citing -> cited` ($\alpha = 0,85$, `5.971` nút, `65.197` cạnh tác giả từ `2.106` trích dẫn nội bộ) | Top 3: **Carlos Guestrin** & **Tianqi Chen** (`0,011890`, in-weight 489), **Jure Leskovec** (`0,008975`, in-weight 663) | [focus3155_pagerank.json](reports/focus3155_pagerank.json) |
| **Cộng đồng & Mạng cơ quan** | Weighted **Louvain** (`seed=42`), **k-core** & chiếu `COLLABORATES_WITH` cấp cơ quan cao nhất | **1.220 cộng đồng** (`1.026` cụm ≥ 3 tác giả, $Q = 0,969$, cực đại `k = 48`); **1.282 cơ quan / 6.904 cặp** (Top 1: Alibaba × Tsinghua, `17` bài chung) | [BAO_CAO_FOCUS3155.md](reports/BAO_CAO_FOCUS3155.md) · [SOCIAL_FOCUS3155.md](reports/SOCIAL_FOCUS3155.md) |
| **NER CRF & Cặp ngữ nghĩa Qwen** | `SciER-BIO-CRF` (`5.575` câu train) + `Qwen3.5-4B` cục bộ trên `3.155` bài + chấm mù 2 lượt AI | NER Micro-F1 **0,6895** (test) / **0,5870** (khác miền); **182 cặp** qua lọc, **160/182 (87,91%)** được 2 AI cùng ủng hộ ($\kappa = 0,545$) | [scier_ner.json](reports/scier_ner.json) · [ai_comparison.json](reports/ai_comparison.json) |
| **Định danh, ROR & Toàn văn** | Kiểm tra từng lượt ký ORCID/OpenAlex, đối chiếu ROR API v2 và bóc tách HTML/PDF | Phân giải **12.817 tác giả / 16.988 lượt ký**; ROR xác nhận **191/194** cạnh `PART_OF`; **596 bài toàn văn** (`480` bài có **1.883 từ khóa**) | [author_resolution.json](reports/author_resolution.json) · [identity_fulltext.json](reports/identity_fulltext.json) |
| **Làm giàu SLM ≤ 9B (Kaggle)** | `Qwen/Qwen3.5-9B` (NF4, Kaggle GPU T4) hợp nhất 2 vòng (`v24` + `v26`) | **1.510/1.518 (99,47%)** mẫu hợp lệ; tập `asia84` đạt **F1 hậu lọc 0,5405** (gấp **2,16×** baseline quy tắc `v5`) | [BAO_CAO_SLM_EXTRACT_V26.md](reports/BAO_CAO_SLM_EXTRACT_V26.md) |
| **GraphRAG đầu cuối & Hồi quy** | `Qwen3.5-4B` + `qwen3-embedding:0.6b` + BM25 + kiểm đường ngữ nghĩa 2 bước | **24/24** nguồn & offset hợp lệ, **15/15** đường 2–4 hop, **12/12** trích dẫn đúng chiều, **5/5** từ chối, **160/160** đường ngữ nghĩa đồng thuận (`320` bước), **16/16** hồi quy xã hội (`76` lượt cạnh) | [BAO_CAO_GRAPHRAG_QWEN.md](reports/BAO_CAO_GRAPHRAG_QWEN.md) · [semantic_audit.json](reports/semantic_audit.json) · [social_regression.json](reports/social_regression.json) |

Bộ 7 biểu đồ phân tích 300 DPI đi kèm trong `reports/figures/`: [Tier & Năm](reports/figures/fig01_papers_by_tier_and_year.png) · [Phân giải tác giả](reports/figures/fig02_author_disambiguation_and_email.png) · [14 quan hệ](reports/figures/fig03_14_relationships_distribution.png) · [Phân phối bậc](reports/figures/fig04_degree_distribution_loglog.png) · [Lĩnh vực & Chủ đề](reports/figures/fig05_fields_and_topics_distribution.png) · [Top cơ quan & quốc gia](reports/figures/fig06_top_organizations_and_countries.png) · [Lõi mạng đồng tác giả](reports/figures/fig07_coauthor_core_network.png).

---

## 5. Hướng dẫn cài đặt & chạy nhanh

### Yêu cầu môi trường
- Python **3.11+** (đã kiểm định đầy đủ trên Python 3.14).
- Không cần GPU hay Neo4j để chạy ứng dụng web, bản đồ chủ đề, mạng cơ quan và chế độ hỏi đáp bằng chứng ngoại tuyến.

### Bước 1: Cài đặt thư viện và mở ứng dụng Streamlit

```bash
git clone https://github.com/vizhozhh/Team15_AuthorGraph.git
cd Team15_AuthorGraph

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Mở ứng dụng phân tích 5 trang & GraphRAG
.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false

# (Tùy chọn) Mở giao diện chấm mù độc lập cho thành viên nhóm
.venv/bin/python -m streamlit run review_app.py --server.address 127.0.0.1
```

*(Khi cần huấn luyện lại mô hình NER CRF hoặc tính lại phép chiếu FastRP/UMAP từ đầu, cài thêm `requirements-ner.txt` hoặc `requirements-projections.txt`.)*

### Bước 2 (Tùy chọn): Bật SLM `≤ 9B` cục bộ qua Ollama hoặc qua OpenRouter

1. **Chạy hoàn toàn cục bộ với [Ollama](https://ollama.com/):**
   ```bash
   ollama pull qwen3.5:4b
   ollama pull qwen3-embedding:0.6b
   ```
2. **Hoặc dùng mô hình `≤ 9B` qua OpenRouter:** Sao chép `cp -n .env.example .env`, điền `OPENROUTER_API_KEY` rồi chọn chế độ **OpenRouter (đám mây)** trong nút **Cài đặt chatbot** (hệ thống tự khóa danh sách chỉ nhận các model đã xác minh tổng tham số `≤ 9B`).

### Chạy hỏi đáp nhanh từ dòng lệnh (CLI)

```bash
# Chế độ ngoại tuyến BM25 + bằng chứng đồ thị
.venv/bin/python scripts/chat_v2.py "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?" --bm25
.venv/bin/python scripts/chat_v2.py "Bài nào dùng UltraSTF trên bộ dữ liệu LargeST?" --bm25

# Chế độ kết hợp Qwen3.5-4B + embedding cục bộ
.venv/bin/python scripts/chat_v2.py "Làm sao để phát hiện gian lận trên đồ thị?" --qwen
```

---

## 6. Kiểm thử & Tái lập kiểm định

```bash
# 1. Chạy toàn bộ pytest (vệ sinh bảo mật, PageRank, NER/Semantic, Social, Chấm mù AI, Phiên chat & AppTest UI)
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider

# 2. Xác minh lớp quan hệ xã hội, lớp ngữ nghĩa và khóa mã băm xác minh trên Focus3155
.venv/bin/python scripts/audit_social.py
.venv/bin/python scripts/audit_semantic.py

# 3. Tính lại & xác minh bảng PageRank và kết quả trích xuất Kaggle Qwen3.5-9B (v26)
.venv/bin/python scripts/run_pagerank_focus3155.py --verify
.venv/bin/python slm_extraction/verify_kaggle_b2.py

# 4. Chạy bộ kiểm định phát hành tổng hợp (thêm --live nếu đang bật Ollama cục bộ)
.venv/bin/python scripts/audit_all_public.py
```

Xem chi tiết biên bản kiểm định: [release_audit.json](reports/release_audit.json) · [audit_validation.json](reports/audit_validation.json) · [audit_forecast_backtest.json](reports/audit_forecast_backtest.json) · [audit_forecast_graph_backtest.json](reports/audit_forecast_graph_backtest.json).

---

## 7. Cấu trúc thư mục dự án

```text
.
├── app.py                         # Ứng dụng Streamlit 5 trang (sidebar ẩn/hiện, đa phiên chat & GraphRAG)
├── review_app.py                  # Ứng dụng Streamlit chấm mù độc lập cho người đánh giá (.local_review/)
├── CACH_HOAT_DONG.md              # Tài liệu giải thích chi tiết luồng dữ liệu, thuật toán và giới hạn
├── requirements.txt               # Thư viện Python chính (nhẹ, chạy ngay không cần PyTorch)
├── requirements-ner.txt           # Thư viện tùy chọn khi huấn luyện lại mô hình NER CRF
├── requirements-projections.txt   # Thư viện tùy chọn khi tính lại bản đồ UMAP / thu thập HTML-PDF
├── docker-compose.yml             # Cấu hình container Neo4j cục bộ kèm plugin GDS
├── .env.example                   # Mẫu biến môi trường (Neo4j & OPENROUTER_API_KEY tùy chọn)
├── src/research_atlas/
│   ├── chat.py & chat_sessions.py # Bộ định tuyến câu hỏi Việt/Anh, tra mã ORCID/OpenAlex, 1-4 hop & lưu phiên
│   ├── answering.py & slm.py      # Tổng hợp câu trả lời SLM <= 9B (Ollama / OpenRouter) có khóa số liệu
│   ├── semantic.py & aliases.py   # Truy vấn ngữ nghĩa 2 bước & từ điển gộp bí danh theo loại thực thể/ROR
│   ├── social.py & social_neo4j.py# Dựng 11 quan hệ xã hội từ bài nguồn & đồng bộ Neo4j
│   ├── review.py & reviewed.py    # Quản lý phiếu chấm mù, ghép 2 lượt AI & tọa độ đoạn trích thân bài
│   ├── verification.py            # Lớp phủ khả nghịch: phân giải tác giả theo lượt ký, ROR v2 & 596 bài toàn văn
│   ├── neo4j_graph.py             # Bộ nạp/truy vấn đồ thị con trực tiếp từ Neo4j Focus3155 (22 loại cạnh)
│   ├── evidence_graph.py          # Dựng đồ thị con kiểm chứng & giao diện SVG tương tác (assets/)
│   ├── dense.py & lexical.py      # Chỉ mục ngữ nghĩa qwen3-embedding:0.6b, hợp nhất RRF và BM25
│   ├── insights.py & trends_ui.py # Xu hướng 2 kỳ, kiểm định Fisher + Benjamini-Hochberg & bản đồ FastRP/UMAP
│   ├── network_overview.py & network_ui.py # Small-World, PageRank, Louvain, mạng cơ quan & bảng định danh
│   ├── community_map.py, dashboard.py, group_dialogue.py, collaboration_profile.py # Cụm nhóm nghiên cứu
│   ├── forecast.py & graph_forecast.py     # Kiểm nghiệm dự báo holdout 2025 (chuỗi thời gian & đồ thị)
│   └── pagerank.py & small_world.py        # Thuật toán PageRank 2 phép chiếu & kiểm định thế giới nhỏ
├── data/
│   ├── focus3155/                 # Đồ thị ứng dụng lõi 3.155 bài báo (JSONL/CSV & SHA-256 manifest)
│   ├── focus3155_embeddings/      # Chỉ mục vector 3.155 x 1.024 chiều (index.npz)
│   ├── semantic/                  # Mô hình scier.crfsuite, 26.183 lượt thực thể & 182 cặp ngữ nghĩa Qwen
│   ├── social/                    # 421.966 cạnh xã hội (11 loại, khóa mã băm), cây tổ chức, topic_map.json (FastRP/UMAP) & html_index
│   ├── reviewed/                  # Kết quả đồng thuận 2 lượt AI (160/182) & 93 đoạn trích thân bài
│   ├── verification/              # Phân giải 12.817 tác giả, kiểm chứng ROR v2, 596 toàn văn & phép chiếu
│   └── enrichment_300/            # Tập 300 bài đối chiếu & 133 ứng viên quy tắc ban đầu
├── crawl/                         # Pipeline thu thập arXiv, OpenAlex, HTML/TEI, chuẩn hóa tác giả/ROR & tạo cạnh
├── slm_extraction/                # Pipeline trích xuất quan hệ Qwen3.5-9B trên Kaggle GPU T4 & 3 tệp ZIP (v26)
├── neo4j/                         # Hướng dẫn & bộ truy vấn Cypher (semantic, social, review, base5000)
├── evaluation/                    # Bộ câu hỏi khóa SHA-256, mẫu chấm gốc (review/) & gói chấm mù AI vòng 1-2
├── scripts/                       # Toàn bộ script huấn luyện CRF, trích xuất, kiểm chứng, nạp Neo4j & audit
├── docs/                          # Hợp đồng dữ liệu, quy trình đánh giá & ảnh chụp giao diện (screenshots/)
├── reports/                       # Báo cáo kỹ thuật (.md), biên bản JSON đối chiếu & 7 biểu đồ 300 DPI
└── tests/                         # Bộ kiểm thử tự động pytest (bảo mật, SNA, ngữ nghĩa, xã hội, chấm AI & UI)
```

---

## 8. Dựng đồ thị Neo4j (Focus3155 ứng dụng & Base5000 nền)

Dự án hỗ trợ **hai kho Neo4j độc lập theo `scope`** (xem chi tiết tại [neo4j/README.md](neo4j/README.md)):

1. **Đồ thị ứng dụng `Focus3155` (`18.119` nút · `92.883` cạnh · `12` loại quan hệ — không cần tải thêm ZIP ngoài):**
   ```bash
   cp -n .env.example .env   # Đặt NEO4J_PASSWORD và cổng phù hợp
   docker compose up -d neo4j
   .venv/bin/python scripts/load_focus3155_neo4j.py
   .venv/bin/python scripts/load_focus3155_neo4j.py --verify-only
   .venv/bin/python scripts/check_focus_queries.py
   ```
   Mở Neo4j Browser chạy trực tiếp các truy vấn mẫu: [queries_semantic.cypher](neo4j/queries_semantic.cypher) · [queries_social.cypher](neo4j/queries_social.cypher).
    Để rút gọn một kho cũ (22 loại) về 12 loại: `scripts/trim_neo4j_relations.py` (mặc định chỉ đếm; thêm `--execute` để xóa).

2. **Kho dữ liệu nền đầy đủ `Base5000` (`5.200` bài · `231.307` nút · `2.253.543` cạnh · `18` loại quan hệ):**
   Tệp nén `BTL_V2_Base5000_v1.zip` (~412 MiB, SHA256: `f586222f8d8561cadf77a5f81026140f117c91b57a1cdd70dfe7d9b8e24f1c5b`) vượt ngưỡng 100 MB của GitHub nên được phân phối riêng qua GitHub Releases / gói bàn giao vào thư mục `release-assets/`, sau đó nạp vào một instance Neo4j riêng bằng `scripts/restore_base5000.py` và truy vấn với [queries_base5000.cypher](neo4j/queries_base5000.cypher) hoặc [queries_bigdata.cypher](neo4j/queries_bigdata.cypher).
