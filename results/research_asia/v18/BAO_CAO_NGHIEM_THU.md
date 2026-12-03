# Báo cáo nghiệm thu GraphRAG & Kaggle v18

## 1. Mục tiêu và phạm vi
- Triển khai theo [Kế hoạch v18](../../../data/evaluation/KE_HOACH_V18_ANTIGRAVITY.md), giữ KG `v5`/`v7` và bundle `v12` cho bản demo BTL trong lúc kiểm chứng v18 tại `results/research_asia/v18/`.

## 2. Kết quả Bước 0 & P0-B (Khóa cặp, cutoff, `method_col` và nguồn)
- Đóng băng `16` tệp mốc v17 tại [baseline_manifest.json](baseline_manifest.json); đối chiếu 5 ca lỗi trước/sau tại [audit/before.jsonl](audit/before.jsonl) và [audit/after.jsonl](audit/after.jsonl):
  - **P1 (`Recall@999` / `nDCG@999`)**: `_filter_evs_by_metric_phase` giữ cutoff sau `normalise()` (`\brecall(?:\s+\d+)?\b`, `\bndcg(?:\s+\d+)?\b`), trả `insufficient_evidence` (`metric_not_found_in_evidence`, `0` nguồn) cho `XSimGCL` trên `Yelp`.
  - **P2 (`qqqbench`, `Scientific-things`)**: Chặn token lạ sau `trên`/`on` ngay cả khi viết thường hoặc có gạch nối (`unresolved_entity`, `0` nguồn).
  - **P3 (`method_col = "invalid"`)**: `GraphRAG.__init__` kiểm `isinstance(..., int)` và biên `[0, len(cells))`, nạp an toàn `1.960` event còn lại mà không crash.
  - **P4 (`assertion = "trained_on"`)**: Loader yêu cầu `assertion == "evaluated_on"` và `attribution == "current_paper"` → `0` nguồn cho câu hỏi đánh giá.
  - **P5 (`FLASH-Large` vs `FLASH`, `warm-up stage D`)**: Khớp longest-match loại `FLASH` khi hỏi `FLASH-Large` (`["FLASH-Large", "FLASH-Large", "FLASH-Large"]`), chặn `warm-up stage D` (`0` nguồn).

## 3. Kết quả P0-A (Notebook Kaggle repair & Vòng CPU đầy đủ)
- Sửa `select_jobs()` trong [build_notebook.py](../../../kaggle_qwen35/build_notebook.py) (bỏ `{{...}}` set lồng, kiểm trùng/lạ/sai split trên `rejected_371_manifest.jsonl`, xuất archive riêng `btl_qwen35_<REPAIR_TAG>_results.zip`) và tạo lại [BTL_Qwen35_Kaggle.ipynb](../../../kaggle_qwen35/BTL_Qwen35_Kaggle.ipynb).
- Siết [repair_grounding.py](../../../kaggle_qwen35/repair_grounding.py) (tách `benchmark` danh từ khỏi động từ `benchmarked/benchmarking`, chặn `trained on X` khi câu chỉ đánh giá `Y`) và cập nhật [HUONG_DAN_KAGGLE.md](../../../kaggle_qwen35/HUONG_DAN_KAGGLE.md).
- Chạy vòng CPU thực [v18_kaggle_e2e_cpu.py](../../../scripts/v18_kaggle_e2e_cpu.py) → [e2e_cpu_audit.json](kaggle/e2e_cpu_audit.json): `notebook_ast_ok: true`, `repair_job_counts = {"test": 276, "test_ood": 75, "asia84": 20}`, từ chối manifest trùng/lạ, `grounding_fixtures_ok: true`, `importer_e2e_ok: true`, giữ nguyên digest `1.147` bản ghi gốc hợp lệ.

## 4. Kết quả P1 (Độ phủ theo nguyên nhân & Bảng `2512.12740` / `2202.06701`)
- Nâng [experiment_evidence.py](../../../research_graph/experiment_evidence.py) (`exp-evidence-v7`): bổ sung `#Fields`, `#Training`, `#Actions`, `#Features` vào `CONFIG_TABLE_RE`/`CONFIG_ROW_RE`, tách biến thể ablation (`w/o ...`) và attack/prior-work (`No Attack`, `et al.` trong `2202.06701/S2.T3`) sang `candidate_review.jsonl`. Bundle [experiment_evidence_v18](graphrag/experiment_evidence_v18/experiment_manifest.json) xuất `1.957` events.
- Đánh giá trên `407` ca oracle sạch ([summary_v18.json](graphrag/benchmark/summary_v18.json)):
  - **v18 engine + v18 bundle (@3)**: `paper_hit@3 = 0.9066` (`369/407`), **`exact_cell_hit@3 = 0.7420` (`302/407`)**, chẩn đoán `@12 = 0.7641` (`311/407`); Holdout `14/18` paper, `7/18` exact cell.
  - So `v17 -> v18`: `gained = 0, lost = 0` (loại thống kê/ablation/attack không làm rơi ca đánh giá hợp lệ nào).
  - Nguyên nhân trượt còn lại (`105` ca): `missing_in_ledger = 78`, `filtered_or_mismatched_route = 18`, `below_top_3 = 9`, **`rejected_by_loader = 0`**.

## 5. Kiểm định phát hành & Việc còn mở
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **241 passed in 127.52s** (gồm [test_asia_v18.py](../../../tests/test_asia_v18.py)).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.release_smoke`: **5/5 Đạt** (`T10203 44/55`).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v12_benchmark`: `v9_regression_80` **80/80**, `v11_new_50` **50/50**, `scorer_mutations_all_caught: true`.
- **Việc còn mở**:
  - Giữ KG `v5`/`v7` + bundle `v12` làm cấu hình demo chính thức; bundle v18 lưu ở trạng thái thử nghiệm (holdout mới `7/18` exact cell@3).
  - Nhánh Kaggle đã qua vòng CPU thật trên `BTL_Qwen35_Kaggle.ipynb` tạo mới; chờ chạy pilot GPU trên Kaggle T4 cho `371` ID.
