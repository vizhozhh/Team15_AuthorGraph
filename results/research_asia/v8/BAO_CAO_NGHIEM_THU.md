# Báo cáo Nghiệm thu Đồ thị Nghiên cứu Châu Á v8 (Song song với Kaggle Qwen3.5)

Báo cáo tổng hợp kết quả triển khai ba nhánh song song theo `KE_HOACH_V8_SONG_SONG_KAGGLE_ANTIGRAVITY.md` dưới thư mục `results/research_asia/v8/`.

---

## 1. Bảng Tổng hợp Trạng thái Các Nhánh

| Nhánh | Đầu vào / Phiên bản | Kỳ vọng | Quan sát thực tế | Trạng thái | Đường dẫn minh chứng |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Nhánh C — Demo GraphRAG & OpenAlex** | `v5/collab` + `v7/openalex/cs_ir` | 5/5 ca `release_smoke`, cache hỏng bị chặn, `AppTest` đổi bộ lọc + hash JSON | 5/5 ca `release_smoke` đạt (`T10203` 2024: `44/55`, nhóm 1 = `15`, `max_hops=2 → 0` đường; `2027 → insufficient_evidence`; `cs.IR 2026 + --end-year 2025 → giao rỗng`; `2023 và 2025 → 78/521`); `AppTest` đạt (`stale_banner=True`) | **Đạt** | `results/research_asia/v8/demo_qa/release_smoke.json`, `apptest_v8.json`, `pytest.log` |
| **Nhánh A1 — Bộ nhận kết quả Kaggle** | `scripts/import_kaggle_qwen35.py` + `btl_qwen35_inputs.zip` | Xác thực ZIP, SHA-256, `selected_ids`, Unicode offset, tính lại metric; test trên fixture ZIP giả | Vượt qua toàn bộ fixture ZIP giả (thiếu file, sai SHA-256 1 byte, path traversal, sai tập ID, sai Unicode offset, `valid []`, `pending`, dựng lại 2x trùng khớp). **Chưa nhận kết quả GPU thật từ Kaggle.** | **Đạt (fixture)** / **Chưa có ZIP GPU** | `scripts/import_kaggle_qwen35.py`, `tests/test_asia_v8.py` |
| **Nhánh B1/B2 — Trích xuất đoạn & bảng HTML** | 24 bài `cs.IR` (12 mỗi kỳ) + fixture UnifieR `2205.11194v2` & Survey `2206.02631v4` | ≥20/24 bài có HTML, giữ section/table + `rowspan`/`colspan`, tách `current_paper` vs `prior_work` vs `trained_on` | **24/24** bài có HTML & block (`16/24` bài có **238** sự kiện thực nghiệm, so với `2/24` bài và `3` sự kiện từ `title+abstract`); fixture UnifieR & Survey đạt 100% | **Đạt** | `results/research_asia/v8/experiment_evidence/paired_report.json`, `blocks.jsonl`, `experiment_events.jsonl`, `candidate_review.jsonl` |
| **Cổng đưa cạnh vào đồ thị & Neo4j thử nghiệm** | Cổng SciER + 84 bài | Chỉ dựng `relations_graph` khi có ZIP GPU đạt cổng | Chờ ZIP kết quả GPU thật từ Kaggle để chạy A1/A2 và đối chiếu cổng | **Chưa chạy** | — |

---

## 2. Chi tiết Nhánh C — Demo GraphRAG Độc lập với GPU (`results/research_asia/v8/demo_qa/`)

- **Kiểm thử toàn bộ (`pytest.log`)**: **196 passed** (bao gồm `tests/test_asia_v8.py`).
- **Kết quả `scripts/release_smoke.py` (`release_smoke.json`)**:
  - `C1_T10203_2024_h2`: `44/55` bài, Cộng đồng 1 = `15` bài, `0` đường 3-hop, toàn bộ 8 nguồn thuộc năm 2024 và có `work_id` — **Đạt**.
  - `C2_T10203_2024_h3`: `3` đường 3-hop hợp lệ năm 2024, xác nhận bài `2403.12660` gắn `https://openalex.org/W4401863288` trong Cộng đồng 1 — **Đạt**.
  - `C3_T10203_2027`: `mode = insufficient_evidence`, `0` bài, `0` nguồn — **Đạt**.
  - `C4_csIR_2026_end2025`: `mode = insufficient_evidence`, `0` bài — **Đạt**.
  - `C5_csIR_2023_2025`: `78/521`, toàn bộ nguồn thuộc `2023` hoặc `2025` — **Đạt**.
- **Streamlit `AppTest` (`apptest_v8.json`)**: Xác nhận JSON tải về chứa `kg_sha256` và `cohort_manifest_sha256`, đồng thời hiện cảnh báo kết quả cũ (`stale_banner_on_filter_change = True`) khi người dùng đổi bộ lọc năm.

---

## 3. Chi tiết Nhánh A1 — Bộ nhận Kết quả Kaggle (`scripts/import_kaggle_qwen35.py`)

- Đã cài đặt đầy đủ kiểm tra an toàn `ZipFile`, đối chiếu SHA-256 trong `run_manifest.json.outputs`, kiểm tra `input_manifest_sha256` và `checkpoint_signature`, kiểm tra tập ID trong `predictions_<split>.jsonl` so với `selected_ids`, kiểm tra `source[start:end] == quote` theo chỉ số Unicode Python, và tính lại metric bằng `kaggle_qwen35/btl_eval.py`.
- Đã kiểm chứng toàn bộ bằng fixture ZIP giả trong `tests/test_asia_v8.py`. Trạng thái dữ liệu GPU: **Chưa nhận kết quả GPU thật từ Kaggle**; khi có ZIP thật (ví dụ `results/research_asia/v8/kaggle/inbox/btl_qwen35_full.zip`), chạy:
```bash
.venv/bin/python -m scripts.import_kaggle_qwen35 \
  --input-bundle kaggle_qwen35/btl_qwen35_inputs.zip \
  --results-zip results/research_asia/v8/kaggle/inbox/btl_qwen35_full.zip \
  --output results/research_asia/v8/kaggle/review/full-9b
```

---

## 4. Chi tiết Nhánh B — Thí điểm HTML Section & Table (`results/research_asia/v8/experiment_evidence/`)

- **Độ phủ 24 bài `cs.IR` (`paired_report.json`)**:
  - Tải & cache HTML thành công **24/24** bài (12 bài `2022–2023`, 12 bài `2024–2025`), vượt mốc khả thi `20/24`.
  - Biến thể `title + abstract`: `2/24` bài có sự kiện (`3` sự kiện).
  - Biến thể `title + abstract + HTML sections/tables`: **16/24** bài có sự kiện (**238** sự kiện được chấp nhận), toàn bộ các trường hợp `trained_on_only`, `prior_work_or_survey`, `negated_or_future`, `descriptive_mention_only` được ghi lý do loại trong `candidate_review.jsonl`.
- **Fixture UnifieR (`2205.11194v2`) & Survey (`2206.02631v4`)**: Đạt 100% trong `tests/test_asia_v8.py`.
