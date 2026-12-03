# Báo cáo Nghiệm thu Đồ thị Nghiên cứu Châu Á sau v5 (v6)

Báo cáo tổng hợp kết quả triển khai ba phần **A (Sửa luồng GraphRAG & chốt P0/Neo4j)**, **B (Thí điểm trích xuất quan hệ SciER & đối chứng 84 bài)** và **C (Mở rộng chủ đề OpenAlex trên 158 bài `cs.IR`)** tại `results/research_asia/v6/`.

---

## 1. Bảng Tổng hợp Trạng thái Nghiệm thu (`A1` → `C`)

| Hạng mục | Đầu vào / Phiên bản | Kỳ vọng | Quan sát thực tế | Trạng thái | Đường dẫn minh chứng |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **A1. Chuẩn hóa kỳ, vai trò & tầng** | KG v5 (`16.451` nút, `115.008` cạnh) | Hỗ trợ năm đơn (`2023`), giao khoảng năm, tách `2026`, `2027` thiếu bằng chứng, đủ vai trò & tầng (`B_title`) | `2023`: `31/228` (`13,60%`); `2027`: `insufficient_evidence`; giao `2023` vs `2025`: `insufficient_evidence`; `B_title`: `4/67` | **Đạt** | `research_graph/rag.py`, `tests/test_asia_v6.py` |
| **A2. Câu trả lời, `ranking_metric` & 3-hop** | `cs.IR` 2024–2025, `max_hops=2,3` | Hiển thị `PageRank đồng tác giả`, nạp `category_trends` vào `fact_bank()`, đường 3-hop hợp lệ | `ranking_metric = coauthor_pagerank`, `fact_bank` có `trend`/`group`/`multi_hop_path`, `max_hops=2` trả `0` đường | **Đạt** | `research_graph/arxiv_categories.py`, `results/research_asia/v6/p0/answer_cs_ir.json` |
| **A3. Validator P0, Streamlit & Neo4j** | `validate_asia_v5.py`, `AppTest`, `sync-neo4j --scope asia-v5` | `8/8` ca P0 đạt, `AppTest` gửi câu hỏi đạt, đồng bộ Neo4j 2 lượt trùng khớp & Cypher nhóm 1 = `28` | `P0-01..P0-08` đạt; `pytest` **189 passed**; `AppTest` đạt; Neo4j `first == replay` (`16.451` nút, `115.008` cạnh, nhóm 1 = `28`, `asia-v2` nguyên vẹn) | **Đạt** | `results/research_asia/v6/p0/acceptance_p0.json`, `pytest.log`, `streamlit_apptest.json`, `neo4j_cypher_verify.json` |
| **B1. Khóa đối chứng & chấm cặp âm SciER** | `SciER/LLM` (`db347813...`, `test=854`, `test_ood=580`) | Chấm `entity_recall@6/12`, `pair_recall`, và chấm có cặp âm | `dict_rules`: `pair_recall = 0,2864` (`test`), `0,0050` (`test_ood`); E2E F1 = `0,1214` / `0,0071` | **Đạt** | `results/research_asia/v6/scier/dataset_manifest.json`, `candidate_recall.json`, `evaluation.json` |
| **B2. Ứng viên mở & Verifier API** | Cohort 3 doc/split + `OpenRouterSLM` (`liquid/lfm-3-1.7b:free`) | So 4 biến thể (`dict_rules`, `open_rules`, `dict_verifier`, `open_verifier`) | `open_rules` tăng `pair_recall` (`0,3392` / `0,0547`) & `test_ood` F1 (`0,0252`), nhưng `open_verifier` gặp `HTTP 429` (`SLMRateLimitError`) | **Chưa đạt** (do API 429) | `results/research_asia/v6/scier/evaluation.json`, `cohort_manifest.json` |
| **B3. Cổng tạo `relations_graph/`** | Cổng tăng F1 cả `test` & `test_ood` + `EVALUATED_ON` 84 bài | Chỉ tạo `v6/relations_graph/` khi qua cả SciER và 84 bài (`2/0/12`) | Không tạo `relations_graph/` vì `open_rules` giảm precision trên `test` (`0,0742 < 0,1214`) và API bị 429; fixture âm đạt `100%` | **Chưa chạy** (chưa qua cổng B2) | `tests/test_asia_v6.py`, `scripts/eval_scier_v6.py` |
| **C. Thí điểm OpenAlex 158 bài `cs.IR`** | `158` bài (`56` ở 2022–2023, `102` ở 2024–2025) | **≥85%** khớp ở mỗi kỳ, `0` mơ hồ, tái lập cache, dựng đồ thị thử nghiệm `OpenAlexTopic` | `2022–2023`: **56/56 (100,0%)**; `2024–2025`: **96/102 (94,12%)**; tổng `152/158 (96,20%)`, `0` mơ hồ; đã thêm `16` nút `OpenAlexTopic` & `152` cạnh `HAS_OPENALEX_TOPIC` | **Đạt** | `results/research_asia/v6/openalex/pilot_manifest_158.json`, `pilot_results.json`, `knowledge_graph_openalex.json.gz` |

---

## 2. Chi tiết Phần A — Sửa GraphRAG, Demo v5 & Đồng bộ Neo4j (`results/research_asia/v6/p0/`)

- **Kiểm thử tự động**: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider` → **189 passed in 3.86s** (`results/research_asia/v6/p0/pytest.log`).
- **Ma trận P0 (`acceptance_p0.json`)**:
  - `P0-01` → `P0-08` đều **Đạt**, trong đó `P0-06` đã loại bỏ điều kiện `or`, xác minh đầy đủ thứ tự nút, chiều cạnh, năm `2024–2025`, `paper_ids` trên hai cạnh gắn bài, `extractor == "weighted_louvain"` và tồn tại fixture năm `2024` (`2404.00621` / `2403.12660`).
- **Streamlit `AppTest` (`streamlit_apptest.json`)**: Mở `app.py` với `RESEARCH_OUTPUT=results/research_asia/v5/collab`, gửi câu hỏi `"Tỷ trọng truy hồi thông tin thay đổi thế nào và cộng đồng nào có nhiều bài trong 2024–2025?"`, nhận `mode = retrieval_only`, `unique_papers = 102`, `total_groups = 40`, `paths_count = 8`, không có exception.
- **Đồng bộ Neo4j (`neo4j_cypher_verify.json`)**:
  - Chạy `sync-neo4j --scope asia-v5` 2 lần (`first`, `replay`) cho kết quả JSON trùng khớp 100%, `deleted_nodes_or_edges = 0`.
  - Cypher xác nhận `ResearchGraphSnapshot {kgScope: 'asia-v5'}` có `16.451` nút, `115.008` cạnh, `hash = 4c4c6518cd4d23187bda5a352e6265ea71107de0643101b7cb8c9fb42909cdee`; truy vấn 3-hop `cs.IR ← Paper ← Author → community:1` giai đoạn `2024–2025` trả về đúng **28** bài; phạm vi `asia-v2` (`16.199` nút, `108.461` cạnh) được giữ nguyên vẹn.

---

## 3. Chi tiết Phần B — Benchmark SciER & Đối chứng 84 bài Châu Á (`results/research_asia/v6/scier/`)

- **Full splits (`SciER/LLM`, `test = 854`, `test_ood = 580` câu)**:
  - `dict_rules`: `test` `pair_recall = 0,2864`, E2E micro `F1 = 0,1214`; `test_ood` `pair_recall = 0,0050`, E2E micro `F1 = 0,0071`.
  - `open_rules`: `test` `pair_recall = 0,3392`, E2E micro `F1 = 0,0742`; `test_ood` `pair_recall = 0,0547` (**tăng 11x**), E2E micro `F1 = 0,0252` (**tăng 3,5x**).
- **So sánh 4 biến thể trên cohort (`cohort_manifest.json`)**:
  - `open_rules` trên `test_ood` đạt `Evaluated-With TP = 1, F1 = 0,1538` (so với `0` của `dict_rules`).
  - `dict_verifier` và `open_verifier` dùng `liquid/lfm-3-1.7b:free` bị chặn bởi `SLMRateLimitError (HTTP 429)` nên dừng an toàn theo quy tắc B2.5.
- **Đối chứng 84 bài châu Á**: giữ nguyên `EVALUATED_ON` ở mức `TP/FP/FN = 2/0/12` (`F1 = 0,2500`), toàn bộ fixture âm (`trained on X and evaluated on Y`, phủ định, kế hoạch tương lai) đạt `100%` trong `tests/test_asia_v6.py`. Do chưa vượt cổng B2, chưa sinh `v6/relations_graph/`.

---

## 4. Chi tiết Phần C — Thí điểm OpenAlex 158 bài `cs.IR` (`results/research_asia/v6/openalex/`)

- **Độ phủ theo kỳ (`pilot_results.json`)**:
  - `2022–2023`: **56/56 (`100,0%`)** — Đạt cổng ≥85%.
  - `2024–2025`: **96/102 (`94,12%`)** — Đạt cổng ≥85%.
  - Tổng: **152/158 (`96,20%`)**, **0 ánh xạ mơ hồ**, chi phí `$0,00`.
- **Đồ thị thử nghiệm (`knowledge_graph_openalex.json.gz`)**: Đã bổ sung **16 nút `OpenAlexTopic`** và **152 cạnh `HAS_OPENALEX_TOPIC`** (gắn nhãn *“Chủ đề dự đoán từ OpenAlex”*, nguồn `openalex_qwen3_8b_predicted`), nâng tổng đồ thị thử nghiệm lên `16.467` nút và `115.160` cạnh.
