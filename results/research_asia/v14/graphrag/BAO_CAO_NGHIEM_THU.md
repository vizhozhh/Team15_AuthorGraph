# Báo cáo Nghiệm thu GraphRAG v14

## 1. Bước 0 — Khóa mốc & Tái hiện 4 ca đỏ
- Khóa hash snapshot v5/v7, manifest/ledger/blocks v12 và tóm tắt `lxml` v13 tại [baseline_manifest.json](baseline_manifest.json).
- Lưu 4 probe lỗi trước sửa cùng ca đối chứng dương tại [audit/before.jsonl](audit/before.jsonl) và kết quả sau sửa tại [audit/after.jsonl](audit/after.jsonl):
  - `B1_tampered_dataset_id` (đổi `Taobao` → `ImageNet` trên `S5.T1/r41:c1` và tính lại `ledger_sha256`) → bị chặn, trả `insufficient_evidence`.
  - `B2_empty_blocks_nonempty_ledger` (`blocks.jsonl` rỗng có hash hợp lệ + ledger khác rỗng) → bị chặn (`experiment_layer_status="invalid"`, `0` sự kiện).
  - `B3_pid_trained_on` (`Bài 2407.10112 có huấn luyện EmerG trên Taobao không?`) → bị chặn (`experiment_assertion_mismatch`).
  - `B4_pid_reversed_role` (`Bài 2407.10112 đánh giá Taobao trên EmerG phải không?`) → bị chặn (`experiment_direction_mismatch`).

---

## 2. P0-A — Oracle `lxml` chặt tới ô & 7 Mutation từng trường
- [run_v14_html_eval.py](../../../scripts/run_v14_html_eval.py) đọc độc lập 24 HTML cache bằng `lxml.html`:
  - **24/24** file HTML khớp SHA-256 với `.meta.json` và xác minh được version (từ chối file bị sửa SHA với `0` oracle).
  - Xử lý mở rộng `rowspan`/`colspan`, hỗ trợ cả bảng Method-theo-cột (`2311.10501/S4.T4` `CoWPiRec`) và Method-theo-hàng nhiều tầng header (`2406.08827/S5.T3` `XSimGCL–Yelp` tại `S5.T3.2.1.8.6`; `2407.10112/S5.T1` `EmerG–Taobao` tại `S5.T1.2.42.2`, `61.58(0.03)`).
  - Bỏ qua và ghi lý do cho **30 bảng** không phải bảng kết quả (gồm `2509.20904/S4.T11` với lý do `config_or_ablation_axes_no_method`) tại [skipped_tables.jsonl](experiment_evidence/skipped_tables.jsonl).
  - **1.002 bản ghi oracle** thuộc **15 bài** (8 dev / 7 holdout, **456 ca**).
  - **`7/7` mutation từng trường riêng bị bắt** (`M1_wrong_row_only`, `M2_wrong_cell_only`, `M3_wrong_value_only`, `M4_wrong_dataset_only`, `M5_wrong_predicate_only`, `M6_wrong_version_only`, `M7_swap_to_citeulike_cell`).

---

## 3. P0-B & P1 — Ràng buộc quan hệ theo block & So sánh v13 vs v14
- **So sánh v13 vs v14 trên cùng oracle 456 ca (15 bài)** ([v13_on_v14_oracle_eval_summary.json](experiment_evidence/v13_on_v14_oracle_eval_summary.json), [v14_on_v14_oracle_eval_summary.json](experiment_evidence/v14_on_v14_oracle_eval_summary.json)):
  - **v13**: `paper_hit@3 = 0.7039`, `figure_hit@3 = 0.2281`, `exact_cell_hit@3 = 0.2281`.
  - **v14**: `paper_hit@3 = 0.7039`, `figure_hit@3 = 0.2281`, `exact_cell_hit@3 = 0.2281` (giữ nguyên độ phủ dương trong khi chặn triệt để các ca sai ngữ nghĩa `B1–B4` và bảo toàn `cs.IR` 2024 = `55` bài, `T10203` 2024 = `44/55`).

---

## 4. Nhánh Kaggle, Di động & Kiểm thử tổng thể
- **Kaggle** ([import_kaggle_qwen35.py](../../../scripts/import_kaggle_qwen35.py)): kiểm tra SHA bắt buộc cho `checkpoint.json` và từng `predictions_<split>.jsonl`, chặn cohort `selected_ids` rỗng, chặn thiếu trường `dataset`/`name` không gây `KeyError`, ghi rõ `full_split_score_ready=false` khi chạy mẫu con. Trạng thái: *Đạt fixture CPU / chờ ZIP GPU thật*.
- **Di động & UI** ([app.py](../../../app.py), [test_asia_v14.py](../../../tests/test_asia_v14.py)):
  - Đã kiểm thử di chuyển **cả KG và bundle** sang thư mục có khoảng trắng (`"demo copy with spaces"`).
  - Trong cùng phiên `AppTest`, khi thay KG tại cùng đường dẫn (`v5` → `v7`), kết quả cũ và nút tải JSON bị ẩn ngay cho tới khi gửi lại câu hỏi.
- **Kiểm thử & Hồi quy**:
  - `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **`222 passed in 93.50s`** ([pytest.log](pytest.log)).
  - `release_smoke`: **5/5 đạt** (`smoke/`).
  - `run_v12_benchmark`: **80/80**, **50/50**, **13/13 mutation** (`benchmark/`).
