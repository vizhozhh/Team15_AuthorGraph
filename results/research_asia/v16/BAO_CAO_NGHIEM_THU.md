# Báo cáo nghiệm thu GraphRAG & Kaggle v16

## 1. Mục tiêu và phạm vi
- Triển khai theo [Kế hoạch v16](../../../data/evaluation/KE_HOACH_V16_ANTIGRAVITY.md), giữ nguyên KG `v5`/`v7` và bundle `v12` cho bản demo BTL trong lúc kiểm chứng nâng cấp v16 tại `results/research_asia/v16/`.

## 2. Kết quả GraphRAG v16 (P0.1 – P0.4)
- **P0.1 — Khóa mốc & phép đo ([baseline_manifest.json](baseline_manifest.json), [run_v16_html_eval.py](../../../scripts/run_v16_html_eval.py))**:
  - Đóng băng SHA-256 cho `12` tệp mốc v15/KG/ZIP Kaggle.
  - Bổ sung `case_hash` và kiểm tra trùng ID, thiếu ID, lệch câu hỏi, lệch `case_hash` trong `score_raw_file` (dừng với `ValueError`).
  - Khóa `24/24` HTML SHA, bỏ qua `28` bảng cấu hình/thống kê/survey, bắt `11/11` mutation (`M1–M8` + `M9_wrong_metric`, `M10_wrong_phase`, `M11_wrong_source_uri`).
  - Trên `383` ca oracle v16 ([summary_v16.json](graphrag/benchmark/summary_v16.json)):
    - **B (`v16 + v12`)**: `paper_hit@3 = 0.5822`, `figure_hit@3 = 0.2637`, `exact_cell_hit@3 = 0.0`.
    - **C (`v16 + v16`)**: `paper_hit@3 = 0.9608`, `figure_hit@3 = 0.8277`, `exact_cell_hit@3 = 0.3995` (`153/383` exact cell; Holdout: `94/97` paper, `78/97` figure, `36/97` exact cell; đóng góp bài lớn nhất `2411.10676` = `36/153 = 23.53%`).
    - Phần giao `221` câu khớp nguyên văn với raw A: `A_v14_v12` `19 / 1 / 0`, `B_v16_v12` `149 / 86 / 0`, `C_v16_v16` `213 / 181 / 110`.
- **P0.2 — Lọc bảng/dòng cấu hình ([experiment_evidence.py](../../../research_graph/experiment_evidence.py))**:
  - `PARSER_VERSION = "exp-evidence-v5"` loại `batch size`, `Adam`, `# Density`, bảng hyperparameter/statistics vào `candidate_review.jsonl`; `experiment_evidence_v16` có `988` event hợp lệ trước subheader-fix và `1.066` event sau subheader-fix với **`0` event cấu hình**.
  - Ca âm `"batch size trên Taobao đạt bao nhiêu?"` trả `insufficient_evidence` (`hyperparameter_not_experiment_eval`, `0` nguồn).
- **P0.3 — Khóa `metric` & `phase` ([rag.py](../../../research_graph/rag.py))**:
  - Giữ đủ `4` pha của `EmerG` trên `Taobao` (`F1`) trong `2407.10112v1`: Cold-Start `13.99(0.05)` tại `S5.T1.2.42.3`, Warm-Up C `15.21(0.02)` tại `S5.T1.2.42.9`.
  - Pha chưa xác minh (`Warm-Up D`) trả `insufficient_evidence` (`0` nguồn), không rơi nhầm về pha khác.
- **P0.4 — Từ vựng có kiểu & UI ([app.py](../../../app.py#L244-L257))**:
  - `GraphRAG.__init__` dựng `verified_exp_datasets` / `verified_exp_methods` từ event đã kiểm → `"SASRec trên Scientific đạt kết quả gì?"` (không ID) trả `2311.10501`, còn `"Scientific collaboration network trends 2020-2024"` vẫn định tuyến đúng sang `topic_trend`.
  - Streamlit liên kết tới `#<cell_dom_id>` (fallback `#<dom_id>`) kèm nhãn `[metric | phase]`.

## 3. Kết quả nhánh Kaggle v16 (P1)
- Giữ nguyên [btl_qwen35_results.zip](../../../btl_qwen35_results.zip). Sửa [import_kaggle_qwen35.py](../../../scripts/import_kaggle_qwen35.py#L309) đọc đúng `model.id` (`Qwen/Qwen3.5-9B`).
- Tách manifest `371` ID bị loại ([rejected_371_manifest.jsonl](kaggle/rejected_371_manifest.jsonl), [error_breakdown.json](kaggle/error_breakdown.json)): `scier_test = 276`, `scier_test_ood = 75`, `asia = 20`.
- Xây dựng bộ ground hai bước & lọc cụm dataset chung ([repair_grounding.py](../../../kaggle_qwen35/repair_grounding.py), [v16_kaggle_repair.py](../../../scripts/v16_kaggle_repair.py)) và kiểm thử offline trên CPU ([cpu_fixture_audit.json](kaggle/cpu_fixture_audit.json)): `all_passed: true` (kiểm occurrence cùng câu, hai đầu thực thể, batch ID, cụm chung `"real world datasets"` → `candidate_generic`, thiếu tên nguyên văn → `invalid`).

## 4. Kiểm định phát hành (P2) & việc còn mở
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **233 passed in 111.90s** (gồm [test_asia_v16.py](../../../tests/test_asia_v16.py)).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.release_smoke`: **5/5 Đạt** (`T10203 44/55`).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v12_benchmark`: `v9_regression_80` **80/80**, `v11_new_50` **50/50**, `scorer_mutations_all_caught: true`, `g14_original_valid: true`.
- `py_compile`: Đạt trên các module đã sửa.
- **Việc còn mở**:
  - Chưa chạy lại Qwen3.5-9B trên GPU Kaggle cho `371` ID lỗi (môi trường local không có GPU T4; pipeline repair 2 bước và manifest đã sẵn sàng).
  - Giữ KG `v5`/`v7` + bundle `v12` cho demo; bundle `experiment_evidence_v16` sẵn sàng thay thế khi cần, vẫn còn biên cải thiện cho bảng `method_in_columns` ngoài `2311.10501`.
