# Báo cáo nghiệm thu GraphRAG v15

## 1. Mục tiêu và phạm vi
- Thực hiện theo [Kế hoạch v15](../../../../data/evaluation/KE_HOACH_V15_ANTIGRAVITY.md), giữ nguyên KG `v5`/`v7` và bundle `v12` làm mốc demo BTL, đồng thời xây dựng bundle thử nghiệm v15 tại [experiment_evidence_v15](experiment_evidence_v15/experiment_manifest.json).
- Khắc phục 4 lỗi đã khóa tại Bước 0 trong [audit/before.jsonl](audit/before.jsonl) và đối chiếu lại trong [audit/after.jsonl](audit/after.jsonl).

## 2. Kết quả P0-A (Oracle HTML `lxml` & 8 mutations)
- Bộ đánh giá [run_v15_html_eval.py](../../../../scripts/run_v15_html_eval.py) khóa SHA-256 trên `24/24` file HTML cache, bỏ qua `41` bảng thống kê/ablation/codebook có lý do, bắt `8/8` mutation từng trường (`mutations_all_caught: true`).
- Mốc **Config A (`v14 + v12`)** trên `363` ca oracle ban đầu ([summary_A.json](benchmark/summary_A.json)): `paper_hit@3 = 0.7658`, `figure_hit@3 = 0.3251`, `exact_cell_hit@3 = 0.0`.

## 3. Kết quả P0-B (4 probe từ Đỏ sang Xanh)
1. **P1 (`Taobao -> MovieLens` trên `2407.10112/S5.T1 r41:c1`)**: `GraphRAG.__init__` kiểm tra Dataset theo phạm vi ô (`header_paths[c_idx]`, section header gần nhất `<= r_idx`, hoặc `caption`) -> chặn `r41:c1` giả mạo ([rag.py](../../../../research_graph/rag.py#L257-L295)).
2. **P2 (Hỏi `F1` không trả nhầm `AUC`)**: `_filter_evs_by_metric_phase` lọc theo metric/phase -> trên bundle `v12` trả `insufficient_evidence` (`intent="metric_not_found_in_evidence"`, `0` nguồn); trên bundle `v15` trả đúng `F1 = 13.99(0.05)` (`S5.T1.2.42.3`).
3. **P3 (Hai cặp tường minh)**: `_extract_explicit_pairs` ghép cặp theo từng mệnh đề (`EmerG + Taobao`, `DeepFM + MovieLens`), triệt tiêu tích Đề-các (`DeepFM + Taobao`, `EmerG + MovieLens`).
4. **P4 (Giới từ đặt trước)**: `"Trên Taobao, EmerG được đánh giá thế nào?"` không còn bị chặn nhầm bởi kiểm tra hướng vai trò, trong khi `"Taobao được đánh giá trên EmerG"` và `"đánh giá Taobao trên EmerG"` vẫn bị chặn (`experiment_direction_mismatch`).

## 4. Kết quả P1 (Parser HTML & so sánh A/B/C)
- [experiment_evidence.py](../../../../research_graph/experiment_evidence.py) (`PARSER_VERSION = "exp-evidence-v4"`) bổ sung `row_dom_id`, `cell_dom_id`, `metric`, `normalized_value`, `method_col`, hỗ trợ bảng **Method-in-columns** (`2311.10501/S4.T4`, `2207.09051/S4.T2`) và **Method-in-rows nhiều tầng** (`2406.08827/S5.T3` XSimGCL `method_col=1`, `2407.10112/S5.T1` tách cả `AUC` và `F1`).
- Độ phủ theo từng tầng ([coverage_by_stage.json](benchmark/coverage_by_stage.json)): `24` HTML -> `24` bài có block (`655` blocks, `204` bảng) -> `21` bài có ledger (`810` events) -> **`21` bài có verified events (`754` events)** ở v15 (so với `18` bài / `280` events ở v12).
- Đánh giá HTML oracle `482` ca ([summary_ABC.json](benchmark/summary_ABC.json)):
  - **B (`v15 + v12`)**: `paper_hit@3 = 0.5685`, `figure_hit@3 = 0.2448`, `exact_cell_hit@3 = 0.0` (Holdout: `0/107` exact cell).
  - **C (`v15 + v15`)**: `paper_hit@3 = 0.8921`, `figure_hit@3 = 0.6992`, `exact_cell_hit@3 = 0.6722` (`324/482` exact cell; Holdout: `101/107` paper, `86/107` figure & exact cell = `80.4%`).
- Đánh giá truy vấn không ID ([no_id_eval.json](benchmark/no_id_eval.json)): `B_v15_v12` đạt `4/8`, `C_v15_v15` đạt `7/8` (vẫn trượt `NID4_sasrec_scientific` do `"Scientific"` chưa nằm trong từ vựng dataset nhánh `0b`).

## 5. Kiểm định hồi quy & việc còn mở
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **228 passed in 94.96s** (gồm [test_asia_v15.py](../../../../tests/test_asia_v15.py)).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.release_smoke`: **5/5 Đạt** (`T10203 44/55`).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v12_benchmark`: `v9_regression_80` **80/80**, `v11_new_50` **50/50**, `scorer_mutations_all_caught: true`, `g14_original_valid: true`.
- **Việc còn mở**:
  - Giữ bundle `v12` + mã `v15` làm cấu hình demo ổn định; bundle `experiment_evidence_v15` bàn giao ở trạng thái thử nghiệm (vì `exact_cell_hit@3` trên `method_in_columns` mới đạt `15/101` và `NID4_sasrec_scientific` còn thiếu từ vựng dataset nhánh `0b`).
  - Nhánh Kaggle độc lập (`Đạt fixture CPU / chờ ZIP GPU`) giữ nguyên trạng thái.
