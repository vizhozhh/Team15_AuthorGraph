# Báo cáo Nghiệm thu GraphRAG v9 (Độc lập với Kaggle Qwen3.5)

## 1. Tổng quan và Mục tiêu
Bản nâng cấp **v9** tập trung vào bốn trụ cột:
1. **P0 — Định tuyến ý định, giải nhập nhằng tác giả, lọc năm rời rạc, toán tử logic & kiểm soát phạm vi**:
   - Truy vấn Paper ID / URL trực tiếp (`2403.12660`, `2405.16789`).
   - Giải nhập nhằng tác giả trùng tên (`Xiangyu Zhao` với 2 ID: `author:4ed38dd0c2bcd73d`, `author:e12c2722ad95a241`) và hỗ trợ `author:<id>` kết hợp danh mục arXiv.
   - Lọc năm rời rạc (`allowed_years`, không nội suy min-max: `GNN` năm 2023 và 2025 = 69 bài; `cs.IR` 2023 và 2025 = `78/521`).
   - Toán tử boolean (`AND`: `GNN và LLM` 2025 = 2 bài; `OR`: `GNN hoặc LLM` 2025 = 126 bài; `NOT`: `LLM nhưng không dùng GNN` 2025 = 88 bài).
   - So sánh trực tiếp hai phía (`cs.IR` 47/293 vs `cs.CL` 38/293 năm 2025; `T10203` 44/55 vs `T10286` 5/55 năm 2024).
   - Lọc `tier` (`T10203` 2024 với `tier=A_venue` = `38/45`) và `role` (`crosslist_only` trả `insufficient_evidence` vì ngoài phạm vi 158 bài `cs.IR` chính).
   - Giao cắt chặt chẽ với CLI (`--start-year 2025 --end-year 2025 --include-partial-2026` trên câu hỏi 2024 trả `0` bài).
   - Từ chối thực thể không tồn tại (`ZebralithQuasar`, `FakeBench`, `T99999` trên v5) với `insufficient_evidence` và `0` bài chứng minh.
2. **P1 — Đường đi đa bước, UI/Explorer và Provenance OpenAlex**:
   - `edge_path()` lọc mọi cạnh song song theo hướng, quan hệ, năm và `paper_ids` trước khi chọn, giữ `edge_id` và `direction`.
   - Đường đi nhiều bước (ví dụ 4-hop `Dagui Chen` <-> `Yuanzhuo Lu`) giữ toàn bộ nguồn chứng minh (`path_witness`) kể cả khi `top_k=1`.
   - `app.py`: tính SHA-256 thực của file manifest (`cohort_manifest_sha256`), vô hiệu hóa kết quả/nút tải cũ khi đổi bộ lọc, hiển thị năm rời rạc không gộp dải, hiển thị duy nhất 1 nút tải JSON, hiển thị `OpenAlex Work ID` kể cả khi `max_hops=2`, và bổ sung `ArxivCategory`/`OpenAlexTopic` vào Explorer.
   - `scripts/build_openalex_v7.py`: đối chiếu chéo `work_id` và `primary_topic` trong `pilot_results.json` với `works_cache.json` để từ chối dữ liệu bị sửa sai lệch.
3. **P2 — Đánh giá Benchmark cục bộ 40 nhóm (80 truy vấn)**:
   - Manifest khóa hash (`cases_v9.json`, `cases_v9_sha256`: `93a404812c3ac32aba16c8797aff75de142309d516223133b16ecbf185a2c0fd`), gồm 12 nhóm metric/filter, 10 nhóm path, 8 nhóm out-of-scope/collision và 10 nhóm semantic discovery (2 cách diễn đạt/nhóm, chia `dev`/`holdout` theo nhóm).
4. **P3 — Bộ phân tích HTML Bảng/Mục Thực nghiệm**:
   - Trích xuất phiên bản arXiv thực (`v1`/`v2` thay vì `"html"`), đồng bộ hash của block tóm tắt với text, hỗ trợ `<figure><figcaption>` trong HTML LaTeXML, loại bỏ token chỉ số (`Recall@10`, `NDCG@20`) khỏi cột phương pháp (đã chặn 4 trường hợp trên `2207.09051`), tách rõ `verified` ledger (`experiment_events.jsonl`) và `candidate` (`candidate_review.jsonl`).

---

## 2. Kết quả Benchmark 40 nhóm / 80 truy vấn (M2)

| Hệ thống | Metric/Filter (24) | Out-of-scope (16) | Path (20) | Semantic Discovery (20) | Dev (40) | Holdout (40) | Tổng (80) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BM25 text** | 0/24 (0.00%) | 3/16 (18.75%) | 0/20 (0.00%) | 4/20 (20.00%) | 3/40 (7.50%) | 4/40 (10.00%) | **7/80 (8.75%)** |
| **BM25 + metadata** | 0/24 (0.00%) | 3/16 (18.75%) | 0/20 (0.00%) | 4/20 (20.00%) | 3/40 (7.50%) | 4/40 (10.00%) | **7/80 (8.75%)** |
| **GraphRAG v8** (baseline M0) | 6/24 (25.00%) | 7/16 (43.75%) | 11/20 (55.00%) | 4/20 (20.00%) | 12/40 (30.00%) | 16/40 (40.00%) | **28/80 (35.00%)** |
| **GraphRAG v9** | **21/24 (87.50%)** | **16/16 (100.00%)** | **12/20 (60.00%)** | **19/20 (95.00%)** | **33/40 (82.50%)** | **35/40 (87.50%)** | **68/80 (85.00%)** |

- **Độ trễ GraphRAG v9** (`results/research_asia/v9/graphrag/benchmark/summary_by_intent.json`):
  - Khởi tạo nguội (tải 2 đồ thị v5 & v7 + dựng chỉ mục BM25): **4376.53 ms**.
  - Truy vấn ấm: **p50 = 11.73 ms**, **p95 = 222.20 ms**.

---

## 3. Kết quả Pilot Bằng chứng Thực nghiệm HTML (P3)
Trên 24 bài báo `cs.IR` đã lưu cache (`results/research_asia/v9/graphrag/experiment_evidence/`):
- **Title + Abstract baseline**: 2/24 bài có sự kiện thực nghiệm (3 sự kiện).
- **HTML Sections + Tables (v9)**: 24/24 bài phân tích được block (655 block), **18/24 bài** trích xuất được **296 sự kiện `verified`**, đồng thời tách **128 mục ứng viên/từ chối** vào `candidate_review.jsonl` với **0 rò rỉ token chỉ số** (`metric_token_leaks = 0`).
- **Đánh giá truy xuất thực nghiệm** (`retrieval_eval.json`):
  - `BM25 blocks` Hit@3: **1.0000** (15/15)
  - `Verified event` Hit@3: **1.0000** (15/15), `same_event_id_at_3`: **1.0000**
  - `Negative rejection rate`: **1.0000** (5/5)

---

## 4. Hiện vật bàn giao
- `results/research_asia/v9/graphrag/m0/`: `baseline_manifest.json`, `v8_repro_*.json`, `v8_benchmark_per_case.jsonl`.
- `results/research_asia/v9/graphrag/benchmark/`: `cases_v9.json`, `per_case.jsonl`, `summary_by_intent.json`, `failure_diff.jsonl`.
- `results/research_asia/v9/graphrag/experiment_evidence/`: `blocks.jsonl`, `experiment_events.jsonl`, `candidate_review.jsonl`, `paired_report.json`, `retrieval_eval.json`.
- `results/research_asia/v9/graphrag/pytest.log` & `tests/test_asia_v9.py`.
