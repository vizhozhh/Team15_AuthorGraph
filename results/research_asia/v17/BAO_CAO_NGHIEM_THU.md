# Báo cáo nghiệm thu GraphRAG & Kaggle v17

## 1. Mục tiêu và phạm vi
- Triển khai theo [Kế hoạch v17](../../../data/evaluation/KE_HOACH_V17_ANTIGRAVITY.md), giữ nguyên KG `v5`/`v7` và bundle `v12` cho bản demo BTL trong lúc kiểm chứng v17 tại `results/research_asia/v17/`.

## 2. Kết quả P0 — Khóa mốc & Sửa phép đo
- Đóng băng SHA-256 `16` tệp mốc v16 tại [baseline_manifest.json](baseline_manifest.json).
- [run_v17_html_eval.py](../../../scripts/run_v17_html_eval.py) dùng `k=3` tường minh (`paper_hit_at_3`, `figure_hit_at_3`, `exact_cell_hit_at_3`) và báo `@12` ở cột chẩn đoán riêng; `score_raw_file` kiểm `response.question`, `case_hash` đủ trường, trùng/thiếu ID.
- Oracle `lxml` khóa `24/24` SHA, `25` bảng bỏ qua, `1.997` bản ghi (`432` ca), tách sạch `Pinterest` và `Gowalla` trên `2406.08827/S5.T4`:
  - **v17 engine + v16 bundle (@3)**: `paper = 0.8056`, `fig = 0.6389`, `exact_cell = 0.5046` (`218/432`).
  - **v17 engine + v17 bundle (@3)** ([summary_v17.json](graphrag/benchmark/summary_v17.json)): `paper = 0.9005` (`389/432`), `fig = 0.6181`, **`exact_cell = 0.6181` (`267/432`, 100% ca trúng bảng đều trúng ô+metric+phase)**; layout cột đạt `23/82` (tăng từ `8/67` v16); Holdout `22/37` paper, `7/37` exact cell; chẩn đoán `@12` đạt `0.7292` (`315/432`).
  - Phần giao `220` câu khớp `response.question` với raw A ([intersection_237.json](graphrag/benchmark/intersection_237.json)): `A_v14_v12 = 174/104/0`, `v17+v16 = 197/169/126`, **`v17+v17 = 207/159/159`**.

## 3. Kết quả P1 — Phục hồi metric & Ràng buộc loader
- **Parser `exp-evidence-v6` ([experiment_evidence.py](../../../research_graph/experiment_evidence.py))**:
  - Bổ sung `NG@\d+`, nhận hàng `<td>` metric header (`2207.05584/S4.T2`, `2512.12740/S4.T2`), nhận metric có cutoff trong cột Metric của bảng theo cột (`2311.10501/S4.T4` `H@10`), thêm `re.I` cho `_find_datasets` (`LAZADA`, `CRITEO`), loại `number of heads`.
  - Bundle [experiment_evidence_v17](graphrag/experiment_evidence_v17/experiment_manifest.json) xuất `2.002` ledger events (`1.668` có metric), loader nạp `1.961` verified events.
- **Loader & Query ([rag.py](../../../research_graph/rag.py))**:
  - `GraphRAG.__init__` kiểm `source_uri`, `row_dom_id`, `cell_dom_id`, `metric`, `phase` đối chiếu đúng ô/header trong `blocks.jsonl` và loại `batch size`/`number of heads` cả trên bundle `v12`.
  - `_filter_evs_by_metric_phase` sửa matching `[rhnp] \d+` sau `normalise()` (`H@10` != `H@50`), trả đúng `"QINI trên TARNet"` (`2511.18997/S5.T2.2.1.6.2 = 0.0214`) và từ chối `Recall@999` (`metric_not_found_in_evidence`).

## 4. Kết quả nhánh Kaggle v17 (P2)
- [v17_kaggle_repair.py](../../../scripts/v17_kaggle_repair.py) đọc trường `error` thật từ checkpoint: `371` ID bị loại (`276 / 75 / 20`), **`0` mục `unknown`** ([rejected_371_manifest.jsonl](kaggle/rejected_371_manifest.jsonl), [error_breakdown.json](kaggle/error_breakdown.json)).
- [repair_grounding.py](../../../kaggle_qwen35/repair_grounding.py) kiểm `source[start:end] == quote`, offset âm/lệch 1 ký tự, `Used-For` sai kiểu, phủ định, tương lai, prior work, contrastive dataset khác, Unicode, dấu chấm trong tên (`v1.0`) → [closed_loop_cpu_audit.json](kaggle/closed_loop_cpu_audit.json) đạt `all_cpu_fixtures_passed: true`.
- Mô phỏng khép kín `runner -> repair ZIP -> merge` giữ nguyên vẹn **`1.147` bản ghi hợp lệ gốc** (`original_1147_digest_preserved: true`). [build_notebook.py](../../../kaggle_qwen35/build_notebook.py) đã có `RUN_MODE = "repair"` + `REPAIR_MANIFEST_PATH`.

## 5. Kiểm định phát hành & Việc còn mở
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **238 passed in 125.12s** (gồm [test_asia_v17.py](../../../tests/test_asia_v17.py)).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.release_smoke`: **5/5 Đạt** (`T10203 44/55`).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v12_benchmark`: `v9_regression_80` **80/80**, `v11_new_50` **50/50**, `scorer_mutations_all_caught: true`.
- **Việc còn mở**:
  - Giữ KG `v5`/`v7` + bundle `v12` cho demo (vì holdout v17 chỉ mới đạt `7/37` exact cell@3); bundle v17 lưu ở trạng thái thử nghiệm.
  - Nhánh Kaggle sẵn sàng cho lượt chạy `RUN_MODE = "repair"` trên GPU Kaggle (`1.147` bản ghi gốc giữ nguyên digest; chưa chạy GPU thực tế tại local).
