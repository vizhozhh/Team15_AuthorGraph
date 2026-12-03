# Báo cáo Nghiệm thu GraphRAG v12 (Bản chốt BTL)

## 1. P0 — Chặn lỗi trả nguồn và Kiểm chứng lớp thực nghiệm HTML
1. **Khóa baseline & Tái hiện 7 ca lỗi v11** ([audit/before.jsonl](audit/before.jsonl), [baseline_manifest.json](baseline_manifest.json)):
   - Lưu đầy đủ hash snapshot v5 (`2af7e2367ddffeda2083bccd7209ba74da738c8ce37ada1404cdc9275ce6f6e0`), v7 (`b9214949742d0c1de11d3fe074c0fb55be6e7f1b9b8ab2fba90a6d58af37fc35`), OpenAlex cache (`f86d4709f20a0c07d83bf0bd2bcaba78b4847d997906005f330b97e1259bbee7`), và toàn bộ 7 ca lỗi v11 trước khi chỉnh sửa.
2. **Kiểm tra chéo & Làm sạch lớp thực nghiệm** ([experiment_evidence.py](../../../research_graph/experiment_evidence.py), [experiment_manifest.json](experiment_evidence/experiment_manifest.json)):
   - Loại bỏ toàn bộ các token không phải phương pháp (`The`, `Furthermore`, `Amazon-CD5`, `MovieLens`), giữ lại **`282` sự kiện `verified`** trên `18/24` bài.
   - Ưu tiên tọa độ bảng thực `#S5.T1` cho `2407.10112v1`:
     - **EmerG → Taobao**: `event_id = fabf5fcfd5efd987`, `dom_id = S5.T1`, `cell_id = r41:c1`, `cell_value = 61.58(0.03)`.
     - **EmerG → MovieLens**: `event_id = 4db3593061d55faf`, `dom_id = S5.T1`, `cell_id = r20:c1`, `cell_value = 75.44(0.05)`.
   - Loader trong [rag.py](../../../research_graph/rag.py) kiểm tra SHA-256 của cả `kg_sha256`, `ledger_sha256` và `blocks_sha256`; khi ledger bị sửa đổi, trả `experiment_layer_status = "hash_mismatch"` và `0` sự kiện trong khi truy vấn KG cấu trúc vẫn hoạt động.
3. **Vượt qua toàn bộ 7 ca đỏ mục 2** ([test_asia_v12.py](../../../tests/test_asia_v12.py)):
   - So sánh `2403.12660` và `2407.10112` khi CLI/UI chọn năm 2025 → `paper_year_conflict`, `0` nguồn.
   - `EmerG trên Taobao giai đoạn 2023–2025` → khớp bài 2024 (`fabf5fcfd5efd987`); `2023 và 2025` → rỗng.
   - `Taobao được đánh giá trên EmerG phải không?` (`experiment_direction_mismatch`) và `EmerG được huấn luyện trên Taobao không?` (`experiment_assertion_mismatch`) → `insufficient_evidence`.
   - `zebralithquasar` (không phân biệt hoa/thường) → `unresolved_entity`, `0` nguồn.
   - `EmerG được đánh giá trên Taobao và ImageNet không?` → `and_satisfied = False`, trạng thái riêng cho từng cặp, chỉ dẫn nguồn `2407.10112` cho Taobao; `OR` → `and_satisfied = True`.
   - Lọc `crosslist_only`, `tier="A_dm_journal"`, `2407.10112v999` → từ chối; `tier="A_venue"` → đạt.

---

## 2. P1 — Scorer v12, 13 Mutation Tests & Đánh giá chia theo Paper ID
- **Scorer v12 & Mutation tests** ([summary_by_task.json](benchmark/summary_by_task.json), [scorer_mutations.json](benchmark/scorer_mutations.json)):
  - **`13/13` mutation bị bắt** (bao gồm `999/1`, thêm nguồn giả, sửa `edge["source"]`, cắt đường còn 1 cạnh nhưng ghi `hops=3`, tráo `work_id`, trích dẫn ngoài cohort).
  - **Hồi quy 80 ca (v9)**: **`80/80` (`100.00%`, `40/40` cặp nhất quán)**.
  - **Tập mới 50 ca (v11 + `N25`)**: **`50/50` (`100.00%`, `25/25` cặp nhất quán)**.
- **Đánh giá thực nghiệm HTML chia dev/holdout theo Paper ID** ([v12_retrieval_eval.json](experiment_evidence/v12_retrieval_eval.json)):
  - `9` bài dev / `9` bài holdout (**0 bài giao nhau**), `16` ca dương, `12` ca âm:
  - **`paper_hit@3 = 1.0000`**, **`event_anchor_hit@3 = 1.0000`**, **`holdout_event_anchor_hit@3 = 1.0000`**, **`pair_accuracy = 1.0000`** (so với `BM25 blocks paper_hit@3 = 0.8750`).
  - **`negative_rejection_rate = 1.0000`** (`12/12`), **`out_of_scope_citations = 0`**.

---

## 3. P2 — Đóng gói Demo, Phân tích Mạng & Đối chiếu BTL
1. **Đóng gói CLI, Streamlit & README**:
   - [app.py](../../../app.py) khóa cache theo hash của cả KG lẫn `experiment_manifest.json`, tự nạp lớp thực nghiệm v12 cho `v5/collab` và hiển thị trạng thái `experiment_layer_status`.
   - 3 truy vấn demo cốt lõi lưu tại `smoke/` (`demo1_t10203_2024.json`, `demo2_emerg_taobao.json`, `demo3_emerg_imagenet.json`) cùng `release_smoke` (`5/5` đạt).
2. **Thống kê phân tích mạng đồng tác giả châu Á (v5)** ([network_analysis.json](../../v5/collab/network_analysis.json), [author_metrics.csv](../../v5/collab/author_metrics.csv)):
   - Mạng đồng tác giả có **9.018 nút** và **982 thành phần liên thông**; ASPL toàn mạng không hữu hạn.
   - ASPL trên các cặp tới được là **6,2877** (trên **23,49%** tổng số cặp); ASPL trong thành phần liên thông lớn nhất (LCC) là **6,2992** với **4.366 nút**; hệ số thế giới nhỏ $\sigma \approx 76,61$ được kết luận trong phạm vi LCC này.
   - Xếp hạng tác giả sử dụng PageRank đồng tác giả và hạt nhân theo `core_number`.
3. **Đối chiếu yêu cầu BTL & Trạng thái mô hình $\le$ 9B**:
   - Hệ thống thu thập văn bản, trích xuất thực thể/quan hệ (metadata + văn bản + HTML bảng/đoạn), kiểm tra chất lượng, phân tích mạng, KG, GraphRAG và giao diện Streamlit đã hoàn thiện và nghiệm thu offline độc lập không cần API.
   - Phần mô hình $\le$ 9B (Qwen3.5 trên Kaggle): **đang chờ file ZIP kết quả đã xác thực**; khi sẵn sàng sẽ nhập qua [import_kaggle_qwen35.py](../../../scripts/import_kaggle_qwen35.py) để đối chiếu bổ sung.

---

## 4. Lệnh tái hiện và Kiểm thử tổng thể
```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```
- Kết quả kiểm thử lưu tại [pytest.log](pytest.log).
