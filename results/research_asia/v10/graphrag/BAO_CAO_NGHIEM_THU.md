# Báo cáo Nghiệm thu GraphRAG v10

## 1. M0 — Khóa baseline có thể chạy lại
- Đã chuẩn hóa entry point kiểm thử (`python -m scripts.build_openalex_v7`) để chạy từ gốc repo không cần `PYTHONPATH`:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
  ```
- Đã khóa toàn bộ phản hồi thô của v9 (`80` truy vấn) tại [baseline_v9_raw.jsonl](m0/baseline_v9_raw.jsonl) và manifest hash tại [baseline_manifest.json](m0/baseline_manifest.json).

---

## 2. M1 — Sửa ý định, toán hạng, đường đồng tác giả & Provenance OpenAlex
1. **Lọc cụm điều khiển & toán hạng trước khi khớp thực thể** ([rag.py](../../../research_graph/rag.py)):
   - Loại bỏ `"thế nào"`, `"bộ dữ liệu"`, `"top"` khỏi bước khớp thực thể `Method:the`/`top` và `Author:Bo Du` (nhưng vẫn giữ tra tác giả `Bo Du` khi người dùng nêu trực tiếp), giúp toàn bộ 8 biến thể `"có liên hệ đồng tác giả thế nào với"` định tuyến đúng sang đường đi `COAUTHOR_WITH` giữa 2 `Author`.
   - Sửa `G06` (`"Tìm các nghiên cứu GNN trong hai năm 2023 và 2025"` -> **69 bài**) và `G11` (`"Top chủ đề có xu hướng tăng trưởng mạnh nhất"` -> `retrieval_only`, 8 nguồn).
2. **Xung đột năm, quan hệ trên Paper ID & so sánh đa năm OpenAlex**:
   - `Bài 2403.12660 năm 2025 nói gì?` -> `insufficient_evidence` (`paper_year_conflict`).
   - `Bài 2403.12660 có dùng FakeBench không?` -> `insufficient_evidence` (`paper_relation_unverified`).
   - `So T10203 2024 với T10286 2025` -> **`T10203`: 44/55** (2024) và **`T10286`: 4/41** (2025, độ phủ ghép 41/47).
   - `T10203 năm 2024` + `author:e12c2722ad95a241` -> **4 bài**.
   - `T10203 năm 2024, tier=B_title` -> **`0/3`** (`retrieval_only`, có dữ liệu trong tầng nhưng 0 bài thuộc chủ đề).
3. **Đường đi nhiều hop & Provenance OpenAlex**:
   - `shortest_evidence_path()` truyền trực tiếp `allowed_relations` và `allowed_years` vào `edge_path()` trong vòng lặp BFS (dùng chung cho CLI và `app.py`).
   - `SeongKu Kang ↔ Sangam Lee`: toàn snapshot cho đường 2 hop (`2601.02708`, `2602.12187`); khi giới hạn `end_year=2025` trả **0 đường**.
   - `Fengran Mo ↔ Weizhi Ma` (2023 & 2025, `max_hops=1`): **0 đường hợp lệ** (cạnh trực tiếp `2406.13996` thuộc năm 2024).
   - [build_openalex_v7.py](../../../scripts/build_openalex_v7.py): kiểm tra lại cặp Paper–Work (DOI/URL arXiv trong `works_cache.json`), từ chối khi hoán đổi 2 `work_id` cùng topic (`2202.06701` ↔ `2206.12401`).

---

## 3. M2 — Scorer kiểm bằng chứng, Mutation tests & Tập kiểm mới 24 nhóm
- **Mutation tests** ([scorer_mutations.json](benchmark/scorer_mutations.json)): **`4/4` đáp án lỗi cố ý bị từ chối** (`M1_wrong_endpoints_missing_edge`, `M2_fake_disambiguation_ids`, `M3_duplicate_source_3x`, `M4_78_521_empty_sources`).
- **So sánh v9 vs v10 trên bộ hồi quy 80 ca với cùng scorer chặt** ([summary_by_task.json](benchmark/summary_by_task.json)):

| Nhiệm vụ | v9 (scorer chặt) | v10 (scorer chặt) |
|---|---:|---:|
| Metric/Filter (24) | 21/24 (87.50%) | **24/24 (100.00%)** |
| Out-of-scope (16) | 16/16 (100.00%) | **16/16 (100.00%)** |
| Path (20) | 10/20 (50.00%) | **18/20 (90.00%)** |
| Semantic Discovery (20) | 19/20 (95.00%) | **20/20 (100.00%)** |
| **Tổng (80 ca)** | **66/80 (82.50%)** | **78/80 (97.50%)** |
| **Nhất quán theo cặp (40 nhóm)** | **28/40** | **39/40** |

- **Tập kiểm mới 24 nhóm (48 ca, độc lập với `cases_v9`)**:
  - **Tổng v10**: **`42/48` (`20/24` nhóm nhất quán cả hai cách hỏi)** — Path: `16/16` (100%), Out-of-scope: `8/8` (100%), Content discovery (không chứa ID): `14/16` (87.50%), Compound logic: `4/8` (50.00%).
  - **So sánh truy xuất Content Discovery (không chứa ID)**: `BM25 text Hit@3 = 0.5625`, `BM25 meta Hit@3 = 0.5000`, **GraphRAG v10 Hit@3 = `0.8750`**, **MRR@8 = `0.8438`**.
  - **Độ trễ**: khởi tạo nguội `4504.98 ms`; ấm theo nhiệm vụ `p50` từ `0.04 ms` (semantic_discovery) đến `128.03 ms` (compound_logic).

---

## 4. M3 — Audit phiên bản HTML, `#S5.T1` `2407.10112`, Retrieval Runner & Demo Slice
- **Phiên bản 24 file HTML cache**: trích xuất chính xác **`10 v1, 9 v2, 4 v3, 1 v4`** (đối chiếu từ URL và metadata HTML thô).
- **Làm sạch bảng & sự kiện** ([experiment_evidence.py](../../../research_graph/experiment_evidence.py)):
  - Toàn bộ **`296`** sự kiện trích xuất trên `18/24` bài đều gắn `ledger_status="verified"`.
  - **0 tọa độ bảng trỏ ô không có chữ số** (giảm từ 79 trong v9).
  - `#S5.T1` (`2407.10112`): loại bỏ cặp tự nối `MovieLens -> MovieLens`, giữ **`EmerG -> MovieLens`** và **`EmerG -> Taobao`** với `dom_id="S5.T1"`.
  - Tích hợp lát cắt sự kiện thực nghiệm đã xác minh vào `GraphRAG` (`verified_experiment_events` trên tra cứu bài báo) và giao diện `app.py`.
- **Runner truy xuất thực nghiệm tái lập** ([retrieval_eval.json](experiment_evidence/retrieval_eval.json)):
  - `16` ca dương (8 dev / 8 holdout), `6` ca âm (bao gồm `label_self_pair` và `wrong_year`): `BM25 blocks Hit@3 = 1.0000`, `verified_event Hit@3 = 1.0000`, `same_event_id@3 = 1.0000`, `negative_rejection_rate = 1.0000`.

---

## 5. Kiểm thử tổng thể
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **`208 passed in 24.90s`** ([pytest.log](pytest.log)).
- `release_smoke`: **5/5 ca đạt** (`smoke/`).
