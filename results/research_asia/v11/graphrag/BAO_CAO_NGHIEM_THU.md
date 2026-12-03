# Báo cáo Nghiệm thu GraphRAG v11

## 1. M0 — Khóa trạng thái trước khi sửa
- Đã khóa phản hồi đầy đủ của v10 trên toàn bộ **128 truy vấn** (`80` hồi quy v9 + `48` tập mới v10) tại [baseline_v10_raw.jsonl](m0/baseline_v10_raw.jsonl) và [baseline_manifest.json](m0/baseline_manifest.json) (`baseline_v10_raw_sha256`: `096cf3c380fdf8f9672c7795588d9820b443f956155afe0b64c76ff8aada446b`).
- Chạy `pytest`, `release_smoke` (`5/5`) và 2 lệnh CLI mẫu vào thư mục tạm trước khi chỉnh sửa mã nguồn.

---

## 2. M1 — Khép kín đường chứng minh và bộ lọc
1. **Một hợp đồng cạnh thống nhất** ([openalex_topics.py](../../../research_graph/openalex_topics.py), [arxiv_categories.py](../../../research_graph/arxiv_categories.py)):
   - `openalex_community_view()` và `category_community_view()` giữ `key` thật của cạnh trong `MultiDiGraph`, xuất đầy đủ `edge_id`, `direction` (`out`/`in`), `source`, `target`, `relation`, `paper_ids`.
   - Hai ca `G14` (`T10203` năm 2024, `max_hops=3`) trả đúng **44/55** kèm 3 đường 3-hop có `edge_id` và `direction` hợp lệ; với `max_hops=2` trả **44/55**, 0 đường 3-hop, đầy đủ `work_id`.
2. **Kiểm bộ lọc khi có Paper ID tường minh** ([rag.py](../../../research_graph/rag.py)):
   - Giao năm từ câu hỏi và tham số CLI/UI (`start_year`, `end_year`): `Bài 2403.12660 nói gì?` với `start_year=2025, end_year=2025` trả `insufficient_evidence` (`paper_year_conflict`), 0 nguồn, 0 sự kiện; trong năm 2024 vẫn trả đúng bài `2403.12660`.
   - `Bài 2407.10112 có đánh giá EmerG trên ImageNet không?` trả `insufficient_evidence` (`paper_relation_unverified`), không đính kèm sự kiện MovieLens/Taobao làm bằng chứng.

---

## 3. M2 — Đính chính benchmark, Mutation tests & Cải thiện truy xuất
- **Oracle Errata** ([oracle_errata.jsonl](benchmark/oracle_errata.jsonl)):
  - Đính chính `N17` (`method:9c26adb26ee86916`: **73 bài** năm 2024) và `N19` (`method:2284455021c9d113`: **47 bài** năm 2024) trực tiếp từ cạnh đồ thị; bổ sung nhóm `N25` (`GNN năm 2014`) để kiểm ca rỗng thật.
- **Mutation tests** ([scorer_mutations.json](benchmark/scorer_mutations.json)): **`7/7` đáp án lỗi cố ý bị bắt** (bao gồm `M5` tráo `2301.04850` không nằm trên cạnh, `M6` đảo `direction`, `M7` trộn 1 đường đúng + 1 đường sai).
- **Kết quả chấm bằng cùng scorer chặt v11** ([summary_by_task.json](benchmark/summary_by_task.json)):

| Bộ kiểm | Phiên bản | Điểm | Nhất quán theo cặp | Ghi chú |
|---|---|---:|---:|---|
| Hồi quy v9 (80 ca) | v10 (trước sửa) | 78/80 (97.50%) | 39/40 | Trượt 2 ca `G14` thiếu `edge_id`/`direction` |
| Hồi quy v9 (80 ca) | **v11** | **80/80 (100.00%)** | **40/40** | +2 ca do sửa hợp đồng cạnh `G14` |
| Tập mới v10 (48 ca) | v10 (oracle cũ) | 42/48 (87.50%) | 20/24 | Mốc lịch sử v10 |
| Tập mới v10 (48 ca) | v10 (oracle đính chính) | 46/48 (95.83%) | 22/24 | **+4 ca do đính chính oracle `N17`/`N19`** |
| Tập mới v10 (48 ca) | **v11 (oracle đính chính)** | **48/48 (100.00%)** | **24/24** | **+2 ca do sửa mã (`N02_P2`, `N03_P2`)** |
| Tập mới mở rộng + `N25` (50 ca) | **v11** | **50/50 (100.00%)** | **25/25** | Bao gồm ca rỗng thật `N25` |

- **So sánh Content Discovery cùng bộ lọc cứng & `top_k=8`**:
  - `BM25 text Hit@3 = 0.8750` | `BM25 concept-enriched Hit@3 = 0.8750` | **`GraphRAG v11 Hit@3 = 1.0000`**, **`MRR@8 = 1.0000`**.

---

## 4. M3 — Lớp thực nghiệm cấu hình được & Kiểm qua tuyến ứng dụng
- **Lớp ledger cấu hình tường minh** ([rag.py](../../../research_graph/rag.py), [app.py](../../../app.py), [experiment_manifest.json](experiment_evidence/experiment_manifest.json)):
  - Bỏ tự dò CWD trong `GraphRAG.__init__`; hỗ trợ truyền `experiment_ledger` / `experiment_manifest`, kiểm tra `kg_sha256` (từ chối khi lệch hash, trả `experiment_layer_status="absent"` hoặc `"hash_mismatch"` khi thiếu/lệch).
  - Loại bỏ lỗi vai trò `Amazon-CD5 -> Amazon` khỏi tập sự kiện đã xác minh; định tuyến câu hỏi thực nghiệm (`experiment_evidence_qa`) qua `GraphRAG.answer()` cho cả khi có hoặc không có Paper ID.
- **Đánh giá qua tuyến ứng dụng** ([retrieval_eval.json](experiment_evidence/retrieval_eval.json)):
  - **12 ca dương** (`EmerG–Taobao`, `EmerG–MovieLens` và các cặp khác): **`paper_hit_at_3 = 1.0000`**, **`event_and_anchor_hit_at_3 = 1.0000`**, **`pair_accuracy = 1.0000`** (so với `BM25 blocks Hit@3 = 0.7500`).
  - **6 ca âm** (`EmerG–ImageNet`, `EmerG–Taobao 2019`, `Amazon-CD5 -> Amazon`, `MovieLens -> MovieLens`, `ZebralithQuasar`): **`negative_rejection_rate = 1.0000`**, **`out_of_scope_citations = 0`**.

---

## 5. Kiểm thử tổng thể
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: toàn bộ suite (bao gồm [test_asia_v11.py](../../../tests/test_asia_v11.py)) lưu tại [pytest.log](pytest.log).
- `release_smoke`: **5/5 ca đạt** (`smoke/`).
