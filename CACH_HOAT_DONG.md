# Research Atlas — Cách hoạt động của repo

Tài liệu này mô tả repo **như đang có trên đĩa** (nhánh `main`, commit `775cf71`). Các con số lấy từ `README.md`, `data/*/manifest.json`, `reports/` và mã nguồn; tôi chưa chạy lại bộ test hay ứng dụng trong lượt kiểm tra này.

> Lưu ý: repo đã được gọn thành bản phát hành công khai. Các thư mục `research_graph/`, `results/research_asia/v5…v26` và `scripts/run_dataset.sh` mà hồ sơ bàn giao cũ nhắc tới **không còn**. Mã nguồn hiện nằm ở `src/research_atlas/`.

---

## 1. Repo làm gì

Đề bài: xây mạng lưới tác giả và tổ chức nghiên cứu về Data Mining / Data Science / Big Data (KDD, IEEE BigData) từ liên kết giữa tác giả, cơ quan, chủ đề và trích dẫn.

Repo có bốn việc:

1. Chọn **3.155 bài** từ kho Base5000 và dựng đồ thị đồng tác giả, trích dẫn, cơ quan, chủ đề.
2. Phân tích mạng: thế giới nhỏ, PageRank, cộng đồng Louvain, k-core, xu hướng chủ đề, dự báo.
3. Ứng dụng web Streamlit (`app.py`) với 5 trang, trong đó có chatbot **GraphRAG** trả lời có dẫn chứng.
4. Nhánh làm giàu bằng mô hình ngôn ngữ ≤ 9B (Qwen3.5-9B chạy trên Kaggle) để trích quan hệ. Nhánh này chạy ngoài ứng dụng.

---

## 2. Luồng dữ liệu

```text
Kho Base5000 (SQLite, 5.200 bài, 231.307 nút, 2.253.543 cạnh)   <- không nằm trong repo
        │  corpus.build(): lọc "core" + (venue KDD/IEEE BigData  hoặc  từ khóa miền trong tiêu đề)
        ▼
data/focus3155/            3.155 bài · 10.866 tác giả có cạnh · 41.630 cạnh đồng tác giả · 2.106 trích dẫn nội bộ
        │  manifest.json giữ SHA-256 từng tệp; load_artifacts() kiểm hash mỗi lần nạp
        ▼
FocusCorpus (search_data.py)  ──►  chỉ mục: byline, cơ quan, chủ đề, trích dẫn, đồ thị networkx
        │
        ├─► Phân tích: pagerank.py · small_world.py · insights.py (Louvain) · forecast.py · graph_forecast.py
        ├─► GraphRAG:  chat.py + answering.py + lexical.py (BM25) + dense.py (embedding) + slm.py
        └─► Giao diện: app.py + *_ui.py + evidence_graph.py
```

Điểm cần nhớ: toàn bộ ứng dụng chạy trên **tập con đã đóng băng** `data/focus3155/`, không cần Neo4j hay GPU.

---

## 3. Dữ liệu

### 3.1. `data/focus3155/` (lõi của ứng dụng)

| Tệp | Nội dung |
| --- | --- |
| `papers.jsonl` | 3.155 bài: tiêu đề, abstract, DOI, arXiv ID, năm, venue, `selection_reason` |
| `authors.jsonl`, `organizations.jsonl` | Nút tác giả và tổ chức (có `nameVariants`) |
| `authorships.jsonl` | Tác giả – bài – cơ quan, kèm trường nguồn và tên gốc |
| `coauthor.csv` | Cạnh đồng tác giả: `source,target,weight,paper_ids` |
| `citation_events.jsonl` | Trích dẫn giữa hai bài trong tập, kèm bằng chứng |
| `paper_topics.jsonl` | 4.450 dòng gán chủ đề, mỗi dòng có `quote`, `start`, `end`, `field` |
| `manifest.json` | Số đếm và hash |

Cách chọn 3.155 bài (`corpus.py`): bài có `topic_status == "core"` và thuộc một trong hai nhóm.

- **1.923 bài** có venue KDD (1.387) hoặc IEEE BigData (536).
- **1.232 bài** có từ khóa miền trong tiêu đề (`data-mining`, `big-data`, `data-science`, `knowledge-discovery`). Các bài này không có venue trong dữ liệu.

Hệ quả: các trang **Xu hướng** và **Dự báo** chỉ dùng bài có venue (KDD, IEEE BigData). Chatbot và các chỉ số mạng dùng cả 3.155 bài.

### 3.2. Chủ đề

`paper_topics.jsonl` có **21 chủ đề** kiểm soát, gán bằng **luật** (`topic:rule:*`), không phải mô hình. Mỗi lần gán lưu đoạn trích và vị trí ký tự trong tiêu đề hoặc abstract. Các chủ đề phổ biến: Big Data Analytics (717), Deep Learning (599), Data Science (385), Representation Learning (384), Large Language Models (372), Recommender Systems (345).

### 3.3. Các gói dữ liệu khác

- `data/focus3155_embeddings/index.npz`: véc-tơ 3.155 × 1.024 chiều (`qwen3-embedding:0.6b`).
- `data/enrichment_300/`: 300 bài để làm giàu thực thể, có **133 ứng viên** do luật sinh (127 Method, 6 Dataset). Manifest ghi `human_annotations_completed: false` và `semantic_predictions_added_to_graph: 0` tại thời điểm xuất gói cũ. Kết quả tích hợp hiện tại ở [manifest ngữ nghĩa](data/semantic/manifest.json).
- Kho đầy đủ Base5000 (SQLite và ZIP 432 MB) **không có trong repo**. `neo4j/README.md` hướng dẫn nạp từ ZIP đặt vào `release-assets/`.

---

## 4. Mã nguồn `src/research_atlas/`

| Module | Vai trò |
| --- | --- |
| `common.py` | Đường dẫn, SHA-256, đọc/ghi JSONL/CSV nguyên tử, chuẩn hóa chuỗi (bỏ dấu), định dạng số kiểu Việt |
| `corpus.py` | `build()` dựng lát cắt 3.155 bài; `load_artifacts()` kiểm hash; `coauthor_graph()` |
| `search_data.py` | `FocusCorpus`: nạp mọi chỉ mục |
| `pagerank.py` | PageRank đồng tác giả và PageRank trích dẫn |
| `small_world.py` | Chỉ số thế giới nhỏ so với đồ thị ngẫu nhiên bảo toàn bậc |
| `insights.py` | Xu hướng hai kỳ và cộng đồng Louvain |
| `forecast.py`, `graph_forecast.py` | Dự báo tỷ trọng chủ đề theo thời gian và theo tín hiệu đồ thị |
| `chat.py`, `answering.py`, `group_dialogue.py`, `collaboration_profile.py` | Hỏi đáp GraphRAG |
| `lexical.py`, `dense.py` | BM25 và tìm kiếm theo nghĩa |
| `slm.py` | Gọi mô hình ngôn ngữ nhỏ (OpenRouter hoặc Ollama cục bộ) |
| `evidence_graph.py`, `assets/evidence_graph.html` | Đồ thị con SVG tương tác |
| `*_ui.py`, `dashboard.py`, `community_map.py` | Các trang Streamlit |
| `benchmark.py` | Bộ chấm cho kiểm định |

---

## 5. Năm trang của ứng dụng (`app.py`)

Chạy bằng `streamlit run app.py`. Thanh bên cho chọn trang, hội nghị (KDD hoặc IEEE BigData) và mốc năm.

1. **Xu hướng.** Với mốc cuối `end ∈ {2023, 2024, 2025}`, kỳ nền là `(end−3, end−2)` và kỳ gần đây là `(end−1, end)`. Với mỗi chủ đề, tỷ trọng = số bài có chủ đề / tổng bài của kỳ. Thay đổi được báo bằng **điểm phần trăm**. Bảng được sắp theo mức tăng (`insights.build_view`).
2. **Mạng xã hội.** Chỉ số thế giới nhỏ, PageRank hai phép chiếu, Louvain và k-core.
3. **Nhóm nghiên cứu.** Cộng đồng Louvain có trọng số (`seed=42`) trên các cạnh đồng tác giả chỉ tính bài trong kỳ đang xét. Giữ nhóm có ít nhất 3 thành viên và ít nhất 2 bài gần đây. Sắp theo số bài gần đây.
4. **Dự báo.** Giữ lại năm 2025 làm tập kiểm. Huấn luyện từ 2020 đến 2024.
5. **Hỏi đáp GraphRAG.** Xem mục 6.

### Cách tính các chỉ số chính

- **PageRank đồng tác giả:** đồ thị vô hướng, trọng số là số bài chung, α = 0,85.
- **PageRank trích dẫn:** đồ thị có hướng *citing → cited* giữa các tác giả. Cạnh sinh từ mỗi trích dẫn nội bộ, bỏ trường hợp tác giả trích chính mình.
- **Thế giới nhỏ:** tính trên thành phần liên thông lớn nhất (4.233 nút, 20.419 cạnh). So sánh với 12 đồ thị ngẫu nhiên bảo toàn bậc. README báo σ ≈ 81,63. Báo cáo cũng nêu giới hạn: phép so sánh này không giữ kích thước nhóm tác giả của từng bài, nên clique do bài báo có thể làm tăng hệ số cụm. `corpus.team_null()` là phép kiểm độ nhạy cho việc này.
- **Dự báo theo thời gian** (`forecast.py`): thử 4 phương pháp (`naive`, `mean_two`, `damped`, `linear`). Chọn phương pháp có sai số tuyệt đối trung bình (MAE) thấp nhất trên hai năm kiểm định 2023 và 2024. Danh sách chủ đề tăng yêu cầu ít nhất 5 bài hỗ trợ và tăng ≥ 0,5 điểm phần trăm, lấy tối đa 3.
- **Dự báo theo đồ thị** (`graph_forecast.py`): hồi quy Ridge trên ba đặc trưng: thay đổi tỷ trọng năm trước, mức vượt trội theo đồng tác giả, mức vượt trội theo trích dẫn. Mỗi năm chỉ dùng bằng chứng đã công bố tới hết năm đó.

README báo kết quả holdout 2025 ở KDD: Ridge theo thời gian 1,552 điểm phần trăm, mô hình đồ thị 1,559, giữ nguyên 1,574. Chênh lệch nhỏ, mô hình đồ thị **không** vượt rõ ràng.

---

## 6. GraphRAG: cách một câu hỏi được trả lời

Điểm thiết kế quan trọng: **mô hình ngôn ngữ không được dùng để khẳng định sự kiện trong đồ thị.** Sự kiện đến từ truy vấn có kiểu trên dữ liệu đã kiểm. Mô hình chỉ giúp chọn đoạn trích và diễn đạt.

Luồng trong `FocusChat.answer()` (`chat.py`):

1. **Chuẩn hóa** câu hỏi (bỏ dấu, chữ thường) rồi xử lý chào hỏi, câu ngoài miền (thời tiết, bóng đá…), từ chối với thông báo phạm vi.
2. **Định tuyến bằng luật/regex** sang một ý định: thế giới nhỏ, PageRank, xếp hạng nhóm, xếp hạng chủ đề, cặp tác giả (bài chung, đếm bài), đường nối nhiều bước, trích dẫn, tra bài, hồ sơ cộng tác, xu hướng, hoặc tìm văn bản tự do.
3. **Nhận diện thực thể** bằng `AliasIndex` trên tên tác giả, cơ quan và tiêu đề. Gặp tên trùng thì trả về danh sách để người dùng chọn thay vì đoán.
4. **Lọc phạm vi** theo năm và hội nghị rút từ câu hỏi (ví dụ "từ năm 2022", "ở KDD").
5. **Đường nối**: tìm kiếm theo chiều rộng trên đồ thị đồng tác giả, tối đa **4 bước** (`MAX_HOPS`), chỉ đi qua cạnh có bài nằm trong phạm vi lọc. Giới hạn 100.000 lần kiểm tra láng giềng để tránh nổ.
6. **Tìm văn bản** khi không có thực thể rõ: BM25 trên tiêu đề, abstract, tác giả, cơ quan, chủ đề. Nếu có Ollama và `qwen3-embedding:0.6b` thì dùng thêm embedding. Chế độ `hybrid` hợp nhất hai thứ hạng (hằng số RRF 60, trọng số 0,30 từ khóa và 0,70 embedding).
7. **Chọn đoạn trích** (`answering.py`): cắt câu từ abstract, giữ vị trí ký tự để dẫn chứng đúng nguyên văn.
8. **Soạn câu trả lời.** Khi bật SLM, mô hình tổng hợp 2–4 câu kèm trích dẫn `[S1]…[S3]`. Khi tắt, câu trả lời dựng thẳng từ bằng chứng.
9. **Kiểm chứng**: mỗi câu trả lời kèm đồ thị con, đường suy luận và danh sách bài, nên người đọc kiểm được từng bước.

Có ba chế độ trả lời: Offline (chỉ bằng chứng), Ollama cục bộ (`LocalOllamaSLM`, danh sách mô hình ≤ 9B, chỉ nhận địa chỉ localhost), và OpenRouter (`liquid/lfm-3-1.7b:free`). `slm.py` từ chối mô hình không có trong danh sách đã kê tham số.

---

## 7. Nhánh làm giàu bằng mô hình ngôn ngữ (`slm_extraction/`)

Nhánh Kaggle gốc được giữ để đối chiếu. Nhánh CRF và Qwen cục bộ bổ sung quan hệ có dẫn chứng vào ứng dụng.

- `kaggle_qwen35/`: notebook và `btl_runner.py` chạy `Qwen/Qwen3.5-9B` (NF4, GPU T4) trên hai việc: trích quan hệ Method–Dataset và Method–Task trên tập SciER, và trích Dataset trên 84 bài châu Á.
- Mỗi đầu ra phải qua kiểm tra nghiêm ngặt: quote phải xuất hiện đúng trong văn bản, vị trí hợp lệ, đúng loại và hướng quan hệ. Đầu ra không qua kiểm tra bị loại, không sửa tay.
- `results_zips/` giữ ba ZIP kết quả (lần chạy gốc, vòng sửa 1, vòng sửa 2). `b2_round2_final/` là bản hợp nhất cuối.
- `verify_kaggle_b2.py` kiểm lại ZIP và số liệu báo cáo.

Kết quả hợp nhất (`b2_final_kaggle_report.md`): **1.510/1.518** mục hợp lệ, còn 8 mục lỗi. Với tập châu Á (84/84 mục), F1 sau lọc là **0,5405**. F1 của SciER vẫn thấp: Evaluated-With 0,1603 và Used-For 0,1333 trên tập test.

Đối với nhánh Kaggle, chỉ nạp lượt nhắc đúng nguồn thuộc Focus3155. Nhánh mới huấn luyện CRF trên SciER train và dùng Qwen3.5-4B chấm đề xuất trên các bài Focus3155. Câu hỏi về cặp phương pháp và dữ liệu hoặc bài toán đi qua `semantic.py` và tra dữ liệu dẫn xuất cục bộ đã kiểm hash. Đồ thị hai bước đi từ bài qua phương pháp tới đối tượng, giữ mã bài trên cả hai cạnh. Các cạnh có nhãn ứng viên, chưa được dùng để tính xu hướng hay PageRank. Xem [báo cáo và cách tái lập](reports/SEMANTIC_FOCUS3155.md).

---

## 8. Kiểm định

`scripts/audit_all_public.py` chạy 8 bước ngoại tuyến (và thêm 2 bước nếu dùng `--live` với Ollama), ghi `reports/release_audit.json`:

`pytest` → PageRank → ZIP Kaggle → xu hướng → dự báo → dự báo đồ thị → GraphRAG BM25 → đoạn trích và đường nhiều bước.

- `tests/` kiểm các phần như dữ liệu focus3155 và PageRank, GraphRAG và giao diện, vệ sinh bản phát hành, báo cáo SLM.
- `evaluation/` chứa các bộ câu hỏi đã khóa trước khi chấm: câu hỏi đồ thị mới, kiểm tra đoạn trích, nội dung tiếng Việt, kiểm tra câu trả lời.

Giới hạn nêu trong chính tài liệu của repo (`docs/12_DANH_GIA_BASE5000.md`, các `manifest.json`):

- Nhãn do **người** chấm chưa hoàn tất; `topic_gold` ghi "independent semantic labels pending".
- Các bộ câu hỏi kiểm do tác nhân (agent) viết, không phải chuyên gia độc lập.
- Kiểm máy chứng minh tính toàn vẹn và tái lập, không thay cho độ đúng ngữ nghĩa.

---

## 9. Cách chạy

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false
```

Tùy chọn bật mô hình cục bộ:

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

Hỏi nhanh từ dòng lệnh:

```bash
.venv/bin/python scripts/chat_v2.py "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?" --bm25
```

Kiểm định:

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python scripts/audit_all_public.py
```

Bản Public có [11 quan hệ tính lại từ bài nguồn, chuẩn hóa bí danh, mạng cơ quan và bản đồ chủ đề](reports/SOCIAL_FOCUS3155.md). Mạng xã hội đọc bản tổng hợp từ `reports/social_focus3155.json`. Xu hướng đọc bản đồ từ `data/social/topic_map.json` và tính kiểm định Fisher hai phía với hiệu chỉnh BH trước khi lọc.

Neo4j là tùy chọn. Dùng `scripts/load_focus3155_neo4j.py` cho ứng dụng. Chỉ dùng `scripts/restore_base5000.py` với ZIP 432 MB và cơ sở dữ liệu riêng khi cần kho nền.

---

## 10. Những điều nên biết trước khi dùng hay báo cáo

1. **Không dựng lại được từ đầu trong repo này.** `corpus.build()` cần `data/curated/base5000_v1/` và `data/exports/base5000_core_source_ids/`, cả hai không có trong repo. Có thể dùng `data/focus3155/` đã dựng sẵn.
2. **Tách quan hệ máy đề xuất khỏi dữ liệu đã xác nhận.** Chủ đề vẫn dùng luật. Mỗi bài chỉ được xét tối đa một cặp, nên thiếu cạnh chưa chứng minh bài không dùng phương pháp đó.
3. **Xu hướng và dự báo chỉ dùng bài có venue** (1.923 bài), nên 1.232 bài chọn theo từ khóa tiêu đề không góp vào hai trang này.
4. **Mô hình đồ thị dự báo chưa vượt Ridge theo thời gian** theo số liệu trong README.
5. **PageRank trích dẫn dựa trên 2.106 trích dẫn nội bộ**, một phần rất nhỏ của mạng trích dẫn thật.
6. **Thế giới nhỏ chỉ kết luận trên thành phần lớn nhất** (4.233/10.866 nút), vì toàn mạng có 1.188 thành phần.

---

## 11. Đối chiếu với 4 tiêu chí "Làm giàu và phân tích dữ liệu"

| Tiêu chí | Hiện có trong repo | Còn thiếu |
| --- | --- | --- |
| Thu thập và chọn tập làm giàu | Chọn 3.155 bài theo venue và từ khóa; abstract, DOI, ID có hash; `enrichment_300` | Chưa có nguồn ngoài arXiv/OpenAlex (Wikipedia, báo chí); toàn văn chưa vào ứng dụng |
| Nhận dạng thực thể | 21 chủ đề theo luật và NER CRF trên SciER, có vị trí ký tự | Chưa có điểm NER do người chấm trên Focus3155 |
| Nhận dạng quan hệ | Qwen3.5-4B và bộ lọc câu đồng xuất hiện, truy vấn hai bước trên Focus3155 | [Hai lượt chấm AI](reports/AI_VA_BANG_CHUNG.md), chưa có nhãn người |
| Đánh giá chất lượng đồ thị | Kiểm hash, kiểm máy, bộ câu hỏi khóa trước, kế hoạch gán nhãn người (`docs/12`) | Nhãn người chưa làm; chưa có P/R/F1 trên gold độc lập |
