# Research Atlas — Phân tích Mạng Xã Hội Học Thuật & GraphRAG

**Dữ liệu ứng dụng là Focus3155.** [Báo cáo NER và quan hệ ứng viên](reports/SEMANTIC_FOCUS3155.md) mô tả CRF, bước Qwen3.5-4B cục bộ, kiểm bằng chứng, nạp Neo4j riêng và [giao diện chấm độc lập](review_app.py). Hỏi thử “Bài nào dùng MobileNet-v2 trên bộ dữ liệu ImageNet?” để xem đường hai bước và câu gốc.

[Đánh giá hai bộ AI và toàn văn](reports/AI_VA_BANG_CHUNG.md) · 160/182 cặp ngữ nghĩa được cả hai bên ủng hộ, 22 cặp tách khỏi kết luận. Có nguồn toàn văn cho 180 bài trong nhóm này.

## 1. Kiến trúc hệ thống & Quy mô dữ liệu

```text
  [1] Dữ liệu gốc & Làm giàu            [2] Biểu diễn Đồ thị Tri thức          [3] Phân tích & Ứng dụng Web
  ─────────────────────────────────      ─────────────────────────────          ───────────────────────────────
  arXiv / ar5iv HTML / OpenAlex / ROR ─▶ Kho Neo4j Base5000 (5.200 bài)       ┌─▶ Xu hướng 2 kỳ & Quỹ đạo năm
                 │                       (231.307 nút · 2.253.543 cạnh)       ├─▶ Mạng xã hội (Small-World, PageRank, Louvain)
                 ▼                                │                           ├─▶ Nhóm nghiên cứu (Cụm Louvain & k-core)
  Làm giàu quan hệ SLM ≤ 9B (Kaggle T4)           ▼                           ├─▶ Dự báo Holdout 2025 (Ridge & Đồ thị)
  (slm_extraction/ · Qwen/Qwen3.5-9B)    Tập lõi ứng dụng data/focus3155/ ───┼─▶ Hỏi đáp GraphRAG (Multi-hop 1–4 cạnh)
                                         (3.155 bài · 10.866 tác giả có cạnh · 41.630 └──── Qwen3.5-4B + qwen3-embedding:0.6b / BM25
                                          cạnh đồng tác giả · 2.106 trích dẫn)      + Đồ thị con SVG & Căn cứ theo từng bước
```

### Quy mô các tập dữ liệu đi kèm

| Tập dữ liệu | Vai trò | Quy mô chính | Vị trí / Tài liệu |
| --- | --- | --- | --- |
| **Base5000 (Neo4j)** | Kho đồ thị tổng đầy đủ (scope `btl-v2-base5000-fc7d8c5f8b11`) | **5.200 bài báo** (5.000 nền + 200 mở rộng), **231.307 nút** (`Author`, `Organization`, `Paper`, `Topic`), **2.253.543 cạnh** (`18` loại quan hệ) | [Phục dựng Neo4j](neo4j/README.md) · [Đánh giá Base5000](docs/12_DANH_GIA_BASE5000.md) |
| **`data/focus3155/`** | Tập ứng dụng lõi cho Dashboard SNA, Dự báo & GraphRAG | **3.155 bài báo** có đầy đủ tóm tắt, **10.866 tác giả có cạnh**, **41.630 cạnh đồng tác giả**, **2.106 trích dẫn nội bộ**, chỉ mục vector **3.155 × 1.024 chiều** (`qwen3-embedding:0.6b`, ~13 MiB) | [Báo cáo Focus3155](reports/BAO_CAO_FOCUS3155.md) · [Báo cáo dữ liệu V2](reports/BAO_CAO_DU_LIEU_V2.md) |
| **`data/semantic/`** | Ứng viên Method, Dataset, Task từ Focus3155 | 325 nút sau gộp bí danh, 647 cạnh, gồm 182 cặp đề xuất chưa chấm tay | [Manifest](data/semantic/manifest.json) · [Kiểm Neo4j](reports/neo4j_focus3155.json) |
| **`data/social/`** | 11 quan hệ tính lại trên Focus3155, bản đồ chủ đề và chỉ mục HTML | **421.966 cạnh bổ sung**. Tổng Neo4j Public có **18.037 nút, 504.446 cạnh thuộc 22 loại** | [Quy tắc và số liệu](reports/SOCIAL_FOCUS3155.md) · [Cypher](neo4j/queries_social.cypher) |
| **`data/enrichment_300/`** | Tập 300 bài phục vụ đối chiếu và làm giàu thực thể/quan hệ | `papers.jsonl`, `papers.csv`, `authorships.jsonl`, `entity_candidates.jsonl` | [Hợp đồng Base5000](docs/11_HOP_DONG_BASE5000.md) |

---

## 2. Ứng dụng Web Streamlit (`app.py`) — 5 trang tương tác

Ứng dụng sử dụng thanh điều hướng **sidebar bên trái có nút ẩn/hiện**, đồng bộ bộ lọc **Hội nghị** (`KDD`, `IEEE BigData`) và **Mốc năm so sánh** xuyên suốt các trang phân tích:

1. **Xu hướng:** So sánh biến động tỷ trọng và số bài theo hai kỳ (biểu đồ thanh phân kỳ và Dumbbell), quỹ đạo từng chủ đề qua các năm 2020–2025, đối chiếu chéo KDD ↔ IEEE BigData và bảng dẫn chứng từ khóa trong tiêu đề/tóm tắt. Có kiểm định Fisher, hiệu chỉnh BH và bản đồ gợi ý chủ đề toàn tập.
2. **Mạng xã hội:** Trình bày toàn cảnh các chỉ số SNA trên `focus3155` (nút, cạnh, LCC, thế giới nhỏ $\sigma$ so với 12 đồ thị ngẫu nhiên bảo toàn bậc), **PageRank** theo 2 phép chiếu (*Đồng tác giả vô hướng* & *Trích dẫn có hướng*), cộng đồng **Louvain** và hạt nhân **k-core**. Mạng cơ quan có 6.904 cặp cộng tác, có thể mở bài nguồn của 10 cặp đứng đầu.
3. **Nhóm nghiên cứu:** Khám phá cụm cộng tác Louvain theo hội nghị/chủ đề với sơ đồ cộng đồng Altair dàn ngang (hào quang cam cho hạt nhân `k-core`, trọng số cạnh, tự phân biệt tác giả trùng tên theo mã thực thể), bấm cạnh để lọc bảng **Bài viết chung** và xem **Thành viên / Chủ đề / Cơ quan**.
4. **Dự báo:** Kiểm nghiệm dự báo tỷ trọng năm holdout **2025** theo hai hướng (*Tín hiệu đồ thị* và *Theo tỷ trọng*), trình bày minh bạch khi hồi quy Ridge (`1,552 đpt`) nhỉnh hơn mô hình đồ thị (`1,559 đpt`) và mốc giữ nguyên (`1,574 đpt`) tại KDD, kèm bảng dẫn chứng đồng tác giả/trích dẫn theo từng chủ đề.
5. **Hỏi đáp GraphRAG:**
   - **Trả lời tự nhiên trước, kiểm chứng bên dưới:** Khi bật `Qwen3.5-4B` cục bộ, chatbot tổng hợp **2–4 câu tiếng Việt tự nhiên đi thẳng vào phương pháp/kết luận** kèm trích dẫn `[S1]..[S3]` rồi mới dẫn xuống expander **Kiểm chứng** (`Đồ thị con`, `Đường suy luận`, `Bài báo`).
   - **Hỗ trợ đa dạng câu hỏi:** Hỏi cách làm/phương pháp từ tóm tắt, tra cứu bài theo arXiv/DOI/tiêu đề, đồng tác giả, chủ đề/cơ quan của tác giả, xếp hạng cơ quan/tác giả/nhóm theo chủ đề, biến động xu hướng một chủ đề theo năm (đồng bộ số liệu với trang *Xu hướng*), đường liên hệ **1–4 hop**, đếm bài viết chung, trích dẫn đúng chiều `CITES_PAPER`, PageRank, chỉ số thế giới nhỏ và từ chối ngoài phạm vi.
   - **Cài đặt chatbot & chọn tác giả trực tiếp:** Cho phép chuyển đổi linh hoạt chế độ trả lời (`Qwen3.5-4B cục bộ` vs `Chỉ dùng bằng chứng` offline), phương thức truy xuất (`Embedding`, `BM25 + Embedding`, `BM25`), và hiển thị **nút chọn tác giả có cộng tác ngay dưới câu trả lời** khi gặp tên trùng (ví dụ `Wei Wang`, `Yu Chen`).
   - **Đồ thị con SVG tương tác:** Phân biệt 6 loại thực thể bằng thẻ nút + icon, hỗ trợ **hover làm mờ các nút ngoài láng giềng**, **kéo thả nút trực tiếp** (cạnh và nhãn bám theo), phóng to/thu nhỏ/đặt lại và drawer kiểm chứng chi tiết từng cạnh/đoạn trích.

### Giao diện thực tế & Đồ thị kiểm chứng

| 1. Trang Xu hướng *(2 kỳ & quỹ đạo)* | 2. Trang Mạng xã hội *(Small-World & PageRank)* |
| :---: | :---: |
| ![Trang Xu hướng](docs/screenshots/ui_01_trends.png) | ![Trang Mạng xã hội](docs/screenshots/ui_02_network.png) |

| 3. Trang Nhóm nghiên cứu *(Louvain & k-core)* | 4. Trang Dự báo *(Holdout 2025 & Ridge/Đồ thị)* |
| :---: | :---: |
| ![Trang Nhóm nghiên cứu](docs/screenshots/ui_03_groups.png) | ![Trang Dự báo](docs/screenshots/ui_04_forecast.png) |

| 5. Hỏi đáp GraphRAG *(Qwen3.5-4B tự nhiên + Kiểm chứng)* | 6. Đồ thị tri thức con SVG *(kéo thả & dẫn chứng gốc)* |
| :---: | :---: |
| ![Hỏi đáp GraphRAG](docs/screenshots/ui_05_graphrag.png) | ![Đồ thị tri thức SVG](docs/screenshots/ui_06_knowledge_graph.png) |

---

## 3. Kết quả kiểm chứng (SNA, SLM ≤ 9B & GraphRAG)

| Hạng mục | Phương pháp & phạm vi | Kết quả đã kiểm chứng | Báo cáo |
| --- | --- | --- | --- |
| **Thế giới nhỏ (Small-World)** | LCC đồ thị đồng tác giả (`4.233` nút, `20.419` cạnh trên `1.188` thành phần) đối chứng 12 đồ thị ngẫu nhiên bảo toàn bậc | $C = 0,8741$, $L = 6,5133$, $\sigma = \mathbf{81,63}$ ($C/C_{\text{rand}} = 143,87$; $L/L_{\text{rand}} = 1,76$) | [small_world.json](reports/focus3155/small_world.json) |
| **PageRank đồng tác giả** | Đồ thị vô hướng có trọng số bài chung ($\alpha = 0,85$, `10.866` nút, `41.630` cạnh) | Top 3: **Philip S. Yu** (`0,001398`, deg 136), **Hui Xiong** (`0,000928`, deg 90), **Ruiming Tang** (`0,000659`, deg 65) | [focus3155_pagerank.json](reports/focus3155_pagerank.json) |
| **PageRank trích dẫn** | Đồ thị có hướng `citing -> cited` ($\alpha = 0,85$, `5.971` nút, `65.197` cạnh tác giả từ `2.106` trích dẫn nội bộ) | Top 3: **Carlos Guestrin** & **Tianqi Chen** (`0,011890`, in-weight 489), **Jure Leskovec** (`0,008975`, in-weight 663) | [focus3155_pagerank.json](reports/focus3155_pagerank.json) |
| **Cộng đồng & Hạt nhân** | Weighted **Louvain** (`seed=42`) & **k-core** toàn mạng | **1.220 cộng đồng** (`1.026` cụm ≥ 3 tác giả, Modularity $Q = 0,969$); cực đại `k = 48` | [BAO_CAO_FOCUS3155.md](reports/BAO_CAO_FOCUS3155.md) |
| **Làm giàu quan hệ SLM ≤ 9B** | `Qwen/Qwen3.5-9B` (NF4, Kaggle GPU T4) hợp nhất 2 vòng (`v24` + `v26`) | **1.510/1.518 (99,47%)** mẫu hợp lệ; `asia84` đạt **F1 hậu lọc 0,5405** (gấp **2,16×** baseline quy tắc `v5`) | [BAO_CAO_SLM_EXTRACT_V26.md](reports/BAO_CAO_SLM_EXTRACT_V26.md) |
| **GraphRAG đầu cuối** | `Qwen3.5-4B` (Ollama cục bộ) + `qwen3-embedding:0.6b` + BM25 | **24/24** nguồn & offset hợp lệ (`21/24` top-1), **15/15** đường 2–4 hop, **12/12** trích dẫn đúng chiều, **5/5** từ chối, **10/10** đoạn hồi quy, **16/16** kiểm bổ sung (`76` lượt cạnh) | [BAO_CAO_GRAPHRAG_QWEN.md](reports/BAO_CAO_GRAPHRAG_QWEN.md) · [graphrag_answer_end_to_end.json](reports/graphrag_answer_end_to_end.json) |
| **Kiểm phát hành tổng thể** | 10 bước tự động gồm `pytest`, PageRank, Kaggle v26, UI/Forecast & Live Qwen | **10/10 PASS** (`all_passed = true`) | [release_audit.json](reports/release_audit.json) |

Bộ 7 biểu đồ phân tích 300 DPI đi kèm trong `reports/figures/`: [Tier & Năm](reports/figures/fig01_papers_by_tier_and_year.png) · [Phân giải tác giả](reports/figures/fig02_author_disambiguation_and_email.png) · [14 quan hệ](reports/figures/fig03_14_relationships_distribution.png) · [Phân phối bậc](reports/figures/fig04_degree_distribution_loglog.png) · [Lĩnh vực & Chủ đề](reports/figures/fig05_fields_and_topics_distribution.png) · [Top cơ quan & quốc gia](reports/figures/fig06_top_organizations_and_countries.png) · [Lõi mạng đồng tác giả](reports/figures/fig07_coauthor_core_network.png).

---

## 4. Hướng dẫn cài đặt & chạy nhanh

### Yêu cầu môi trường
- Python **3.11+** (đã kiểm định trên Python 3.14).
- Không cần GPU hay Neo4j để chạy giao diện web và chế độ truy xuất ngoại tuyến.

### Bước 1: Cài đặt thư viện và mở ứng dụng Streamlit

```bash
git clone https://github.com/vizhozhh/Team15_AuthorGraph.git
cd Team15_AuthorGraph

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false
```

### Bước 2 (Tùy chọn): Bật `Qwen3.5-4B` và tìm kiếm ngữ nghĩa cục bộ qua Ollama

Cài đặt [Ollama](https://ollama.com/), kéo hai mô hình nhẹ (≤ 9B tham số) về máy:

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

*(Nếu chưa bật Ollama, ứng dụng và chatbot tự động vận hành trơn tru bằng chế độ **Chỉ dùng bằng chứng** và tìm kiếm **BM25**; bạn cũng có thể chuyển qua lại bất kỳ lúc nào trong nút **Cài đặt chatbot**.)*

### Chạy hỏi đáp nhanh từ dòng lệnh (CLI)

```bash
# Chế độ ngoại tuyến BM25 + bằng chứng đồ thị
.venv/bin/python scripts/chat_v2.py "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?" --bm25

# Chế độ kết hợp Qwen3.5-4B + embedding cục bộ
.venv/bin/python scripts/chat_v2.py "Làm sao để phát hiện gian lận trên đồ thị?" --qwen
```

---

## 5. Kiểm thử & Xác minh hệ thống

```bash
# 1. Chạy toàn bộ unit test, kiểm tra vệ sinh bảo mật, PageRank, Kaggle v26 và AppTest 5 trang
.venv/bin/python -m pytest tests/ -q

# 2. Tính lại & xác minh bảng PageRank trên tập focus3155
.venv/bin/python scripts/run_pagerank_focus3155.py --verify

# 3. Xác minh 3 tệp ZIP và số liệu báo cáo trích xuất Qwen3.5-9B (v26)
.venv/bin/python slm_extraction/verify_kaggle_b2.py

# 4. Chạy bộ kiểm định phát hành (offline: dashboard, dự báo, GraphRAG BM25 & từng cạnh)
.venv/bin/python scripts/audit_all_public.py

# 5. Chạy đủ 10/10 bước kiểm định phát hành bao gồm Qwen3.5-4B & embedding qua Ollama cục bộ
.venv/bin/python scripts/audit_all_public.py --live
```

Xem chi tiết kết quả đối chiếu từng bộ kiểm: [audit_validation.json](reports/audit_validation.json) · [audit_forecast_backtest.json](reports/audit_forecast_backtest.json) · [audit_forecast_graph_backtest.json](reports/audit_forecast_graph_backtest.json).

---

## 6. Cấu trúc thư mục dự án

```text
.
├── app.py                         # Ứng dụng Streamlit 5 trang (sidebar ẩn/hiện + GraphRAG)
├── requirements.txt               # Thư viện Python cần thiết (cài nhẹ, không cần PyTorch)
├── docker-compose.yml             # Cấu hình container Neo4j cục bộ kèm plugin GDS
├── .env.example                   # Mẫu biến môi trường (cổng & mật khẩu Neo4j)
├── .streamlit/config.toml         # Cấu hình theme Streamlit (#0f766e)
├── src/research_atlas/
│   ├── chat.py                    # Bộ định tuyến câu hỏi tiếng Việt/Anh, đường đi 1-4 hop & bộ lọc
│   ├── answering.py               # Tổng hợp câu trả lời Qwen3.5-4B có kiểm chứng nguồn/số liệu
│   ├── group_dialogue.py          # Hội thoại nối tiếp về cụm tác giả, thành viên và bằng chứng
│   ├── collaboration_profile.py   # Truy vết chéo tác giả - cơ quan - chủ đề trên cùng bài báo
│   ├── evidence_graph.py          # Dựng dữ liệu đồ thị con kiểm chứng theo từng bước suy luận
│   ├── assets/evidence_graph.html # Giao diện đồ thị con SVG tương tác (hover, kéo thả, inspect)
│   ├── dense.py & lexical.py      # Chỉ mục ngữ nghĩa qwen3-embedding:0.6b, RRF và BM25
│   ├── insights.py, trends_ui.py  # Phân tích xu hướng hai kỳ, quỹ đạo năm & bảng từ khóa
│   ├── network_overview.py        # Tổng hợp Small-World, Louvain & k-core toàn mạng
│   ├── network_ui.py              # Trang Mạng xã hội & bảng xếp hạng PageRank
│   ├── community_map.py           # Sơ đồ cộng đồng Altair dàn ngang với hạt nhân k-core
│   ├── dashboard.py               # Trang Nhóm nghiên cứu & bằng chứng bài viết chung
│   ├── forecast.py & graph_forecast.py # Kiểm nghiệm dự báo 2025 (Ridge, chuỗi thời gian, đồ thị)
│   ├── pagerank.py & small_world.py    # Thuật toán PageRank (vô hướng/có hướng) & kiểm thế giới nhỏ
│   └── slm.py                     # Kết nối an toàn LocalOllamaSLM (<= 9B) & OpenRouter tùy chọn
├── data/
│   ├── focus3155/                 # Đồ thị ứng dụng 3.155 bài báo (JSONL/CSV & manifest)
│   ├── focus3155_embeddings/      # Chỉ mục vector 1.024 chiều (index.npz)
│   ├── semantic/                  # NER, phán quyết Qwen và các cặp có câu dẫn chứng
│   └── enrichment_300/            # Tập 300 bài làm giàu & ứng viên thực thể
├── slm_extraction/                # Pipeline trích xuất quan hệ Qwen3.5-9B trên Kaggle GPU T4 & 3 tệp ZIP
├── neo4j/                         # Script Cypher & hướng dẫn phục dựng kho Base5000 (5.200 bài)
├── scripts/                       # Các script kiểm chuẩn, phục dựng Neo4j, PageRank & CLI GraphRAG
├── evaluation/                    # Bộ câu hỏi kiểm chứng tiếng Việt, đa bước & trích dẫn đã khóa SHA256
├── docs/                          # Hợp đồng, đánh giá Base5000 & ảnh chụp giao diện (docs/screenshots/)
├── reports/                       # Báo cáo kỹ thuật, JSON đối chiếu & 7 biểu đồ 300 DPI
└── tests/                         # Bộ pytest kiểm thử vệ sinh bảo mật, dữ liệu, thuật toán & giao diện
```

---

## 7. Phục dựng kho dữ liệu Neo4j đầy đủ (Base5000 — 5.200 bài)

Tệp nén **`BTL_V2_Base5000_v1.zip`** (~412 MiB, SHA256: `f586222f8d8561cadf77a5f81026140f117c91b57a1cdd70dfe7d9b8e24f1c5b`) vượt giới hạn tệp lẻ 100 MB của GitHub nên được lưu riêng ngoài kho mã nguồn (đính kèm qua GitHub Releases hoặc gói bàn giao của nhóm) vào thư mục `release-assets/`.

Sau khi tải tệp ZIP vào `release-assets/`, chạy lần lượt theo hướng dẫn tại [neo4j/README.md](neo4j/README.md) để dựng Docker Neo4j, nạp đủ **231.307 nút và 2.253.543 cạnh** và mở các câu truy vấn mẫu trong [queries_base5000.cypher](neo4j/queries_base5000.cypher) hoặc [queries_bigdata.cypher](neo4j/queries_bigdata.cypher).
