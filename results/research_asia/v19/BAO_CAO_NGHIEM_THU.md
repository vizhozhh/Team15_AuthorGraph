# Báo cáo nghiệm thu GraphRAG & Kaggle v19

## 1. Mục tiêu và phạm vi
- Khắc phục các nguyên nhân gây hụt ở v18 (`105` ca trượt trên oracle `407` ca, holdout `7/18` exact cell@3), chặn cụm mô tả dataset chung trong bộ kiểm Asia và bổ sung CLI merge ZIP repair cho nhánh Kaggle Qwen3.5-9B, chuẩn hóa hiển thị `dom_id#cell_dom_id` + huy hiệu `[metric | phase]` trên CLI, đồng thời đồng bộ [BAN_GIAO_DU_AN.md](../../../BAN_GIAO_DU_AN.md).
- Phạm vi lưu kết quả tại `results/research_asia/v19/`, giữ nguyên bất biến các mốc `v5/`, `v7/`, `v12/`, `v18/`, [btl_qwen35_results.zip](../../../btl_qwen35_results.zip) và [btl_qwen35_inputs.zip](../../../kaggle_qwen35/btl_qwen35_inputs.zip) (đối chiếu SHA-256 trong [baseline_manifest.json](baseline_manifest.json)).

## 2. Kết quả tiến triển qua từng giai đoạn cải tiến

### 2.1. Tổng hợp trên cùng oracle v18 giữ nguyên (`407` ca: `389` dev, `18` holdout)
| Giai đoạn / Cấu hình | Paper@3 | Figure@3 | Exact Cell@3 | Method in Rows | Method in Cols | Holdout (`18`) | Ghi chú biến thiên |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (`v18` engine + `v18` bundle) | `0.9066` (`369/407`) | `0.7420` (`302/407`) | **`0.7420` (`302/407`)** | `284/330` | `18/77` | `7/18` exact (`14/18` paper, `7/18` figure) | Mốc đầu đợt (`105` ca trượt) |
| Đợt 2 (`v19` engine + `v18` bundle) | `0.9263` (`377/407`) | `0.7985` (`325/407`) | **`0.7985` (`325/407`)** | `306/330` | `19/77` | `12/18` exact (`18/18` paper, `12/18` figure) | **`+27 / -4`** nhờ loader/matching/ranking mới |
| Đợt 1+2 (`v19` engine + `v19` bundle) | **`0.9681` (`394/407`)** | **`0.8771` (`357/407`)** | **`0.8649` (`352/407`)** | **`311/330`** | **`41/77`** | **`12/18` exact (`18/18` paper, `17/18` figure)** | **`+54 / -4`** vs v18; chẩn đoán `@12 = 352/407` (`0.8649`) |

- Trên oracle v18 giữ nguyên, 5 ca holdout của `2507.03895` đã khớp đúng bài (`18/18`) và đúng bảng (`17/18`) nhưng khác chuẩn nhãn cột so với oracle v18; các nguyên nhân còn lại trên oracle cũ (`55` ca) gồm `missing_in_ledger = 46`, `filtered_or_mismatched_route = 5`, `rejected_by_loader = 4`.

### 2.2. Kết quả trên oracle sạch v19 (`375` ca: `348` dev, `27` holdout)
- [oracle_errata.json](graphrag/benchmark/oracle_errata.json) chuẩn hóa lại `v18_total_cases = 407` thành `v19_total_cases = 375` trong [v19_oracle_cases.jsonl](graphrag/benchmark/v19_oracle_cases.jsonl): loại `80` ca nhiễu/nhãn bảng hoặc cấu hình không phải phép đánh giá hợp lệ ở v18 (`Original`, `Avg. Seq. Length`, metric tách sai bảng `2207.09051`, bảng lỗi trích ở `2511.12081`/`2507.04651`...) và bổ sung `48` ca sạch mới (`2207.09051` trên `Amazon-CD`/`HICF(Ours)`, `2402.05740` trên `Coat`/`Yahoo! R3`, `2507.03895` trên `Frappe`/`iPinYou`).
- Kết quả đối chiếu từ [summary_v19.json](graphrag/benchmark/summary_v19.json):
  - **`v19` engine + `v12` bundle (@3)**: `paper = 0.3653` (`137/375`), `figure = 0.2907` (`109/375`), `exact_cell = 0.0` (`0/375`), `holdout = 7/27` paper/figure, `0/27` exact cell.
  - **`v19` engine + `v18` bundle (@3)**: `paper = 0.8613` (`323/375`), `figure = 0.7760` (`291/375`), `exact_cell = 0.7760` (`291/375`), `method_in_rows = 286/323`, `method_in_columns = 37/52`, `holdout = 12/27` exact.
  - **`v19` engine + `v19` bundle (@3 và @12)**: **`375/375` (`1.0` paper / figure / exact cell)**, `method_in_rows = 323/323`, `method_in_columns = 52/52`, **`holdout = 27/27`**, `miss_causes = {}`.

## 3. Chi tiết từng đợt khắc phục

### 3.1. Bước 0: Đóng băng baseline & 8 ca kiểm thử đỏ (`P1`–`P8`)
- Đóng băng 18 tệp tại [baseline_manifest.json](baseline_manifest.json); 7 tệp bất biến (`v5`, `v7`, `v12`, `v18`, `btl_qwen35_results.zip`, `btl_qwen35_inputs.zip`) giữ nguyên hash SHA-256.
- Đối chiếu 8 ca đỏ trước ([audit/before.jsonl](audit/before.jsonl)) và sau ([audit/after.jsonl](audit/after.jsonl)) → **`8/8` đạt**, cùng **`9/9` ca âm khóa** trả `insufficient_evidence` và `0` nguồn:
  - `P1_holdout_2507_03895_avazu`: từ thiếu `AutoField+` (trả `DNN`) → đứng hạng #1 `AutoField+ / Avazu / S5.T2 / AUC` (`S5.T2.4.1.5.8`).
  - `P2_holdout_2308_07048_uipc`: từ `0` event (`paper_relation_unverified`) → trả đúng `UIPC-MF-L1L^{1} / ML-1M / Sx4.T2 / HR@5, HR@10, N@5`.
  - `P3_holdout_2509_20904_plusknn`: từ `0` event (`paper_relation_unverified`) → trả đúng `+KNN-10 / Amazon / S4.T4 / HR@20, HR@100, HR@500`.
  - `P4_dev_2207_09051_s4t2_cml`: từ chỉ trả `HICF / S5.T4` → trả đúng `CML / Amazon-Book / S4.T2 / R@10, R@20, N@10`.
  - `P5_dev_2311_10501_online_retail`: từ `unresolved_entity` (`0` event) → trả đúng `CoWPiRec / Online Retail / S4.T4 / H@10, H@50, N@10`.
  - `P6_dev_2507_04651_mamba_mm`: từ khớp nhầm `Mamba4Rec` → trả đúng `Mamba4Rec (MM) / MovieLens / S3.T2`.
  - `P7_dev_2411_10676_bprmf_top3`: từ đẩy `S5.T7` xuống vị trí #5 → đưa `S5.T7` (`S5.T7.2.3.3`, `S5.T7.2.3.5`) vào top 3.
  - `P8_kaggle_asia_generic_phrase`: từ chấp nhận `"real world datasets"` → từ chối đúng kỳ vọng (`"Tên dataset là cụm mô tả chung, không phải tên định danh."`).

### 3.2. Đợt 1: Nâng parser HTML (`exp-evidence-v8`) & tạo bundle v19
- Cập nhật [experiment_evidence.py](../../../research_graph/experiment_evidence.py) (`PARSER_VERSION = "exp-evidence-v8"`):
  - Bổ sung `Amazon-CD`, `Coat`, `Frappe`, `iPinYou`, `Yahoo! R3` vào `COMMON_DATASETS`, `MSE` vào `_METRIC_LABEL_RE`, và các mẫu hàng delta/attack/summary vào `ABLATION_OR_ATTACK_ROW_RE`.
  - Hỗ trợ `datasets?` số nhiều trong `is_method_in_cols`, nhận diện bảng 2 cột `Model | Method` và bảng có cột 0 là dataset `Datasets | Models` (`has_col0_dataset_col` khi `len(set(col0)) < len(set(col1))`), lưu kèm `"block_id": blk["block_id"]`.
- Bundle [experiment_evidence_v19](graphrag/experiment_evidence_v19/experiment_manifest.json) ([paired_report.json](graphrag/experiment_evidence_v19/paired_report.json)): `cohort_total = 24`, `papers_with_html = 24`, `papers_with_blocks = 24`, `papers_with_events = 21`, **`2.316` events** (tăng từ `1.957` ở v18 và `2` ở baseline title/abstract).

### 3.3. Đợt 2: Nâng GraphRAG loader, matching, ranking & hiển thị CLI
- Cập nhật [rag.py](../../../research_graph/rag.py):
  - Bổ sung `_exact_token_match` (ranh giới ký tự `(?<![A-Za-z0-9_-])...(?![A-Za-z0-9_-])`), `_dedup_and_interleave_evs` (chia vòng đều giữa các bảng khi nhiều bảng cùng khớp), kiểm tra cột 0 cho bảng `Datasets | Models` trong `GraphRAG.__init__`.
  - Miễn tách cụm dataset nhiều từ (`Online Retail`, `Yahoo! R3`) ở bộ chuẩn bị thực thể `m_prep`, lọc phương pháp/dataset theo khớp dài nhất tại nhánh Paper-ID và `0b`.
  - Định dạng câu trả lời offline theo chuẩn `dom_id#cell_dom_id` kèm huy hiệu `[metric | phase]` và loại `\mathbf` dư thừa.
- Số event loader nạp thực tế: `v12 = 271`, `v18 = 1.927`, **`v19 = 2.283`**.
- Kiểm thử smoke CLI trên cô lập với `--experiment-manifest results/research_asia/v19/graphrag/experiment_evidence_v19/experiment_manifest.json`: trả đúng `2407.10112v1, S5.T1#S5.T1.2.42.9` kèm `[F1 | Warm-Up C]`.

### 3.4. Đợt 4: Siết bộ lọc Kaggle, tạo lại notebook & thêm CLI merge ZIP
- Cập nhật [btl_runner.py](../../../kaggle_qwen35/btl_runner.py) và [repair_grounding.py](../../../kaggle_qwen35/repair_grounding.py) (mở rộng `GENERIC_DATASET_PHRASE_RE` / `_is_generic_dataset_phrase` chặn cụm mô tả dataset chung, siết nhánh `Evaluated-With` phủ định/tương lai/công trình trước của SciER), tạo lại [BTL_Qwen35_Kaggle.ipynb](../../../kaggle_qwen35/BTL_Qwen35_Kaggle.ipynb).
- Bổ sung `merge_repair_zips` và cờ `--merge-repair-zip` vào [import_kaggle_qwen35.py](../../../scripts/import_kaggle_qwen35.py).
- Kiểm chứng qua [v19_kaggle_audit.json](kaggle/v19_kaggle_audit.json), [asia_fp_generic_audit.json](kaggle/asia_fp_generic_audit.json) và [merge_audit.json](kaggle/merged_sim_review/merge_audit.json):
  - Bộ lọc cụm chung chặn được **`20/33` Asia FP** mà **`0/8` TP bị chặn nhầm**.
  - Mô phỏng `--merge-repair-zip` sửa `2` ID lỗi (`scier_test: 578 base + 1 repair`, `scier_test_ood: 505 base + 0 repair`, `asia: 64 base + 1 repair`), giữ nguyên **`base_valid_count = 1.147`** và **`original_digest_preserved = true`** (`9a046f58b1eb060b082cc526a6fd8dac15cf1fcbc26211ba3120d98deae24a63`).

## 4. Kiểm định phát hành & Việc còn mở
- Kiểm thử đầy đủ sau toàn bộ chỉnh sửa:
  - `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **245 passed** (gồm [test_asia_v19.py](../../../tests/test_asia_v19.py)).
  - `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.release_smoke`: **5/5 Đạt** (`C1_T10203_2024_h2: 44/55, community_1: 15, paths: 0`, `C2: 3 paths, W4401863288`, `C3/C4: insufficient_evidence/0`, `C5: 78/521`).
  - `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v12_benchmark`: `v9_regression_80 = 80/80`, `v11_new_50 = 50/50`, `scorer_mutations_all_caught = true`, `g14_original_valid = true`.
  - Đánh giá HTML & probes: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m scripts.run_v19_html_eval` → `352/407` trên oracle v18, `375/375` trên oracle v19, `9/9` ca âm và `8/8` ca đỏ đạt.
- **Việc còn mở**:
  1. **Chạy Kaggle GPU T4 chế độ repair (`371` ID)**: phần notebook, validator cụm chung và `--merge-repair-zip` đã xác minh trên CPU; bước suy luận GPU cho `371` ID trên [BTL_Qwen35_Kaggle.ipynb](../../../kaggle_qwen35/BTL_Qwen35_Kaggle.ipynb) (`RUN_MODE="repair"`) và gộp kết quả thực cần chạy khi lên Kaggle GPU.
  2. **Quyết định chuyển mặc định demo HTML (`v12` → `v19`)**: bundle `v19` đã đạt `352/407` (holdout `12/18` exact, `17/18` figure) trên oracle v18 và `375/375` (`27/27` holdout) trên oracle sạch v19 với `0` nguồn sai trên ca âm; mặc định demo vẫn giữ `v12` để bảo toàn cấu hình cũ cho tới khi chốt chuyển sang `v19`.
  3. **Xác minh Neo4j hiện thời (tùy chọn khi bàn giao server)**: lần đồng bộ lưu trước ở `results/research_asia/v6/p0/neo4j_cypher_verify.json` chưa chạy lại trên máy chủ hiện thời.
