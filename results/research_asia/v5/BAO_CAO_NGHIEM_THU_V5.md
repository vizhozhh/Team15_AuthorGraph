# Báo cáo Nghiệm thu Đồ thị Nghiên cứu Châu Á v5

Báo cáo tổng hợp kết quả triển khai toàn bộ **P0** (bàn giao chính), **P1** (thí điểm OpenAlex) và **P2** (thí điểm SciER) theo đặc tả `KE_HOACH_V5_ANTIGRAVITY.md` dưới thư mục `results/research_asia/v5/`.

---

## 1. Snapshot Chạy được & Kiểm kê Dữ liệu Nền (P0)

- **Nguồn CSV**: `results/research_asia/v2/source/collab/data/dataset/papers_5000.csv` (`2.047` bài châu Á, SHA-256 ghi trong `category_manifest.json`).
- **Đồ thị nền v3**: `results/research_asia/v3/collab/knowledge_graph.json.gz` (`16.372` nút, `111.061` cạnh, `snapshot_sha256 = e74799f300fcb7a74e181f469f5a1741cd3a0b2b8f169c22b359a5d0e1a8cf17`).
- **Bảng danh mục arXiv đóng băng**: `results/research_asia/v5/arxiv_taxonomy.json` lấy từ `https://arxiv.org/category_taxonomy` (`155` mã chính thức, phủ đủ `79/79` mã dùng trong mẫu, `0` mã thiếu tên).
- **Đồ thị v5 đầu ra**: `results/research_asia/v5/collab/knowledge_graph.json.gz` gồm **16.451 nút** và **115.008 cạnh**, `v5_snapshot_sha256 = 4c4c6518cd4d23187bda5a352e6265ea71107de0643101b7cb8c9fb42909cdee`.
- **Đồng bộ Neo4j**: Chưa chạy (không yêu cầu trong ca nghiệm thu cục bộ này; trạng thái: `Chưa chạy`).

Lệnh tái dựng & kiểm tra:
```bash
.venv/bin/python -m scripts.build_asia_v5 --baseline results/research_asia/v3/collab --papers results/research_asia/v2/source/collab/data/dataset/papers_5000.csv --taxonomy results/research_asia/v5/arxiv_taxonomy.json --output results/research_asia/v5/collab
.venv/bin/python -m scripts.validate_asia_v5 --baseline results/research_asia/v3/collab --papers results/research_asia/v2/source/collab/data/dataset/papers_5000.csv --output results/research_asia/v5/collab
.venv/bin/python -m pytest -q -p no:cacheprovider
```

---

## 2. Ma trận Nghiệm thu P0 (`P0-01` → `P0-08`)

Toàn bộ **8/8 ca kiểm tra** trong `results/research_asia/v5/collab/acceptance_p0.json` đều đạt (**P0 Hoàn thành**), kèm bộ kiểm thử tự động `pytest` đạt **186/186 passed** (bao gồm `tests/test_asia_v5.py`).

| Mã ca | Nội dung kiểm tra | Kết quả thực tế | Trạng thái | Artifact đối chứng |
| :--- | :--- | :--- | :---: | :--- |
| **P0-01** | Dựng KG 2 lần từ cùng CSV, v3, bảng tên | `2.047` bài, `79` `ArxivCategory`, `60` mã chính, `2.047` cạnh chính, `1.900` cross-list (`1.319` bài); hash & CSV trùng khớp tuyệt đối | **Đạt** | `category_manifest.json`, `arxiv_category_papers.csv` |
| **P0-02** | Hồi quy đồ thị & chấm 84 bài tham chiếu AI châu Á | `16.451` nút, `115.008` cạnh; toàn bộ cạnh v3 nguyên vẹn; chấm 84 bài đạt `relations_micro F1 = 0,3271`, `ABOUT F1 = 0,3008` | **Đạt** | `evaluation_test_regression.json`, `category_audit.json` |
| **P0-03** | `cs.IR` trên 2022–2023 vs 2024–2025 | Chính: `56/411 (13,63%) → 102/647 (15,77%)` (`+2,14` điểm %); `crosslist_only: 16 → 30`; `any_role: 72 → 132` | **Đạt** | `category_trends.json`, `category_trends.csv` |
| **P0-04** | Độ nhạy theo tầng (`A_venue` & chuẩn hóa 7 tầng) | `cs.IR` `A_venue`: `45/240 → 88/427` (`+1,86` điểm %); chuẩn hóa 7 tầng: `+1,25` điểm %. `cs.AI`: toàn mẫu `+1,51` (`23 → 46`) đảo dấu sang `A_venue` `−1,46` (`17 → 24`) | **Đạt** | `category_trends.json`, `research_graph/overview_ui.py` |
| **P0-05** | Câu hỏi kết hợp `cs.IR` + cộng đồng (`top_k=1`) | `102` bài duy nhất, `40` cộng đồng, `128` cặp `(community, paper)`; nhóm `1 = 28` bài, nhóm `0 = 9`, nhóm `6 = 9` (đủ 28 ID khi `top_k=1`) | **Đạt** | `acceptance_p0.json`, `research_graph/rag.py` |
| **P0-06** | Dẫn chứng 3-hop & giới hạn `max_hops=2` | Đường `cs.IR ← Paper ← Author → community:1` đúng năm/bài và provenance Louvain; `max_hops=2` trả `0` đường vượt giới hạn | **Đạt** | `answer_cs_ir.json`, `acceptance_p0.json` |
| **P0-07** | Tách 2026 & mã thiếu dữ liệu | Mặc định tách 2026; chọn rõ 2026 cho `320` bài tổng, `41` bài chính `cs.IR`; `cs.zz` trả `mode = insufficient_evidence` | **Đạt** | `acceptance_p0.json` |
| **P0-08** | Luồng thật CLI/UI tắt API & trực quan hóa | CLI `ask` trả `retrieval_only`, `8` nguồn, `8` đường 3-hop; xuất ảnh xu hướng & cộng đồng `v5_overview_and_3hop.png` | **Đạt** | `answer_cs_ir.json`, `v5_overview_and_3hop.png` |

![Xu hướng danh mục arXiv và Top cộng đồng cs.IR trong v5](file:///Users/vizh/StudyDoc/NAM4/Phân tích mạng xã hội/BTL/results/research_asia/v5/collab/v5_overview_and_3hop.png)

---

## 3. Kết quả Thí điểm P1 — OpenAlex Topics (`results/research_asia/v5/openalex_pilot/`)

- **Mẫu cố định (`pilot_manifest.json`)**: `96` bài (`8` bài/năm 2015–2026, seed `42` theo thứ tự SHA-256).
- **Kết quả (`pilot_results.json`)**:
  - Khớp xác thực có `primary_topic`: **94/96 (`97,92%`)** (`2` bài `not_found` đều thuộc năm 2025), vượt xa cổng mở rộng **≥85%**.
  - Ánh xạ mơ hồ (`ambiguous`): **0**.
  - Độ phủ theo tầng: `A_venue` (`36/36 = 100%`), `B_title` (`21/21 = 100%`), `B_abstract` (`4/4 = 100%`), `A_dm_venue` (`21/22 = 95,45%`), `B_title_other` (`12/13 = 92,31%`).
  - Tái dựng từ `works_cache.json` (`from_cache: true`) cho kết quả đồng nhất; chi phí API: **$0,00**.
- **Trạng thái cổng mở rộng P1**: **Đạt** (`expansion_gate_passed: true`).

---

## 4. Kết quả Thí điểm P2 — Benchmark SciER (`results/research_asia/v5/scier/`)

- **Dữ liệu nguồn (`dataset_manifest.json`)**: `https://github.com/edzq/SciER`, commit `db347813de379eb200e0813bbfee350d67e7c701`, bản `SciER/LLM` cấp câu (`train = 5.575`, `dev = 713`, `test = 854`, `test_ood = 580` câu).
- **Hai quan hệ mục tiêu**: `Method → Used-For → Task` và `Method → Evaluated-With → Dataset` (tách riêng khỏi điểm `Paper → ...` của mẫu châu Á).

| Split SciER | Pair Recall (Ứng viên) | Gold-Pair Classification F1 | End-to-End Local Rules F1 | Trạng thái API Verifier |
| :--- | :---: | :---: | :---: | :--- |
| **`test` (854 câu)** | `0,2912` | **0,9540** | `0,1115` | `Chưa chạy` (chưa cấu hình `OPENROUTER_API_KEY`) |
| **`test_ood` (580 câu)** | `0,0050` | **0,9666** | `0,0060` | `Chưa chạy` (chưa cấu hình `OPENROUTER_API_KEY`) |

**Nhận xét tách bạch theo 3 chuẩn đánh giá:**
1. **Theo metadata arXiv (P0)**: `100%` toàn vẹn (`2.047/2.047` bài, `3.947` cạnh danh mục).
2. **Theo tham chiếu AI châu Á (84 bài khóa)**: giữ nguyên hồi quy v3 (`relations_micro F1 = 0,3271`, `ABOUT F1 = 0,3008`).
3. **Theo benchmark SciER (P2)**: bộ phân loại quan hệ trên cặp thực thể đúng đạt `F1 > 0,95`, nhưng trích xuất ứng viên từ điển đóng (`train+dev`) suy giảm mạnh trên `test_ood` (`pair_recall = 0,0050`), cho thấy chưa nên đưa quy tắc SciER vào snapshot chính khi chưa có bộ nhận diện thực thể mở qua API.
