# Báo cáo Nghiệm thu Đồ thị Nghiên cứu Châu Á v7

Báo cáo tổng hợp kết quả triển khai theo `KE_HOACH_SAU_V6_ANTIGRAVITY.md` tại `results/research_asia/v7/`, ưu tiên hoàn thiện hai luồng bàn giao ngay (**Ưu tiên 1: Bộ lọc GraphRAG & P0** và **Ưu tiên 2: Chủ đề dự đoán OpenAlex 158 bài `cs.IR`**), cùng cải tiến quy tắc mệnh đề & cơ chế checkpoint 429 cho SciER (**Ưu tiên 3**).

---

## 1. Ưu tiên 1 — Chốt Bộ lọc và Số liệu GraphRAG (`results/research_asia/v7/p0/`)

- **Baseline đối chiếu**: `results/research_asia/v5/collab` (`16.451` nút, `115.008` cạnh, Neo4j scope `asia-v5`, hash `4c4c6518cd4d23187bda5a352e6265ea71107de0643101b7cb8c9fb42909cdee`).
- **Kiểm thử tự động**: `pytest -q -p no:cacheprovider` → **192 passed in 12.73s** (`results/research_asia/v7/p0/pytest.log`).
- **Streamlit `AppTest`**: `apptest_v5.json` (`Cho các bài cs.IR ở năm 2023 và 2025?` → `78` bài, `8` đường 3-hop, `recent_years = [2023, 2025]`) — **Đạt**.

| Ca kiểm tra (`matrix_11_cases.json`) | Đầu vào | Kỳ vọng | Quan sát thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| Năm rời 2023 và 2025 | `Cho các bài cs.IR ở năm 2023 và 2025?` | `78/521`, nguồn/đường chỉ ở `[2023, 2025]` | `78/521`, `recent_years=[2023, 2025]`, `source_years_ok=True` | **Đạt** |
| Khoảng liên tục 2023–2025 | `Cho các bài cs.IR từ 2023 đến 2025?` | `133/875`, `[2023, 2024, 2025]` | `133/875`, `recent_years=[2023, 2024, 2025]` | **Đạt** |
| So sánh năm đơn 2023 vs 2025 | `So sánh cs.IR năm 2023 với 2025?` | `31/228 → 47/293` | `31/228 → 47/293`, `recent_years=[2025]` | **Đạt** |
| So sánh 2022–2023 vs 2025 | `So sánh cs.IR 2022–2023 với 2025?` | `56/411 → 47/293` | `56/411 → 47/293`, `recent_years=[2025]` | **Đạt** |
| Giao rỗng khi khóa năm 2023 | `2022–2023 với 2024–2025` + `start=2023, end=2023` | Kỳ sau rỗng, thiếu bằng chứng | `insufficient_evidence`, `0` nguồn, `0` đường | **Đạt** |
| `--start-year 2025` (mặc định vs bật 2026) | `Xu hướng cs.IR?` | `47/293` mặc định; `88/613` nếu bật 2026 | `47/293` (`[2025]`); `88/613` (`[2025, 2026]`, `partial_2026=True`) | **Đạt** |
| `--start-year 2027` | `Xu hướng cs.IR? --start-year 2027` | `insufficient_evidence`, không lỗi `min()` | `insufficient_evidence`, `0` nguồn, `0` đường | **Đạt** |
| Hỏi 2026 (mặc định vs khóa 2025) | `Xu hướng cs.IR năm 2026?` | `41/320` kèm cảnh báo; khóa 2025 giao rỗng | `41/320` (`partial_2026=True`); khóa 2025 → `insufficient_evidence` | **Đạt** |
| Mã hợp lệ có 0 bài (`cs.AR` 2025) | `Xu hướng cs.AR trong năm 2025?` | `0/293`, tỷ trọng 0%, nguồn rỗng | `0/293`, `sources=0`, `paths=0`, `mode=retrieval_only` | **Đạt** |
| Tên miền `arxiv.org` + `cs.IR` | `Hỏi arxiv.org và cs.IR năm 2025?` | Ưu tiên `cs.IR`, trả `47/293` | `code=cs.IR`, `47/293` | **Đạt** |
| Vai trò `crosslist_only` & tầng `B_title` | `role=crosslist_only` / `tier=B_title` (2024–2025) | `30/647` và `4/67` | `16/411 → 30/647`; `1/29 → 4/67` | **Đạt** |
| Stub SLM (`top_k=1,8`, `max_hops=2,3`, 429 fallback) | `test_part_a_matrix_and_stub_slm` | Giữ `56/411 → 102/647`, Cộng đồng 1 = 28 bài, `PageRank đồng tác giả`, `max_hops=2` có 0 đường | Đạt toàn bộ ca stub & fallback | **Đạt** |

---

## 2. Ưu tiên 2 — OpenAlex 158 bài `cs.IR` (`results/research_asia/v7/openalex/`)

- **Dựng lại chỉ đọc cache (`scripts/build_openalex_v7.py`)**: `0` lượt HTTP, đọc cache SHA-256 đã đóng băng từ v6; chạy 2 lần cho cùng `v7_openalex_snapshot_sha256 = e0474bc3a14537b43d8915ddd756e31047c5179edce759900c58147750b86753`, tổng **16.467 nút** và **115.160 cạnh** (`56/56 + 96/102 = 152/158` bài ghép được, `6` bài thiếu ở 2025).
- **Tích hợp UI & GraphRAG (`apptest_v7_openalex.json`, `answer_T10203.json`)**: Đã thêm lựa chọn **“Chủ đề dự đoán từ OpenAlex”** trong `overview_ui.py` và màu/nhãn `OpenAlexTopic` trong `topic_map_dot()`.

| Ca OpenAlex bắt buộc | Kỳ vọng | Quan sát thực tế | Trạng thái |
| :--- | :--- | :--- | :---: |
| `T10203` (Recommender Systems and Techniques) | `42/56 → 74/96`, `+2,08` điểm %, khoảng `[−2,45; +3,43]` | `42/56 → 74/96`, `+2,08` điểm %, khoảng `[−2,45; +3,43]`, `undetermined=True` | **Đạt** |
| `T10286` (Information Retrieval and Search Behavior) | `6/56 → 9/96`, `−1,34` điểm %, khoảng `[−1,89; +3,99]` | `6/56 → 9/96`, `−1,34` điểm %, khoảng `[−1,89; +3,99]`, `undetermined=True` | **Đạt** |
| Cộng đồng `T10203` (2024–2025) | `74` bài, `29` cộng đồng, `96` cặp, nhóm 1 = `24`, nhóm 19 = `8`, đường `2403.12660` | `74` bài, `29` cộng đồng, `96` cặp, nhóm 1 = `24`, nhóm 19 = `8`, cạnh `2403.12660` hợp lệ | **Đạt** |
| `max_hops=2` & mã ngoài phạm vi (`T99999`) | `max_hops=2` trả 0 đường 3-hop; `T99999` thiếu bằng chứng | `max_hops=2` trả `0` đường; `T99999` trả `insufficient_evidence` | **Đạt** |
| `AppTest` bản thử nghiệm OpenAlex | Gửi câu hỏi `T10203` thành công | `matching_papers=74`, `paths=3`, không exception | **Đạt** |

---

## 3. Ưu tiên 3 — Trích xuất Quan hệ SciER & Kiểm soát 429 (`results/research_asia/v7/scier/`)

- **Luật mệnh đề bảo thủ (`scripts/eval_scier_v7.py`, từ điển chỉ lấy từ `train`)**:
  - Phân tích lỗi `Evaluated-With` trên `dev` (`evaluation_v7.json`) và loại bỏ fallback theo khoảng cách, chỉ ghép cùng mệnh đề theo cấu trúc `Chủ thể – Tín hiệu đánh giá – Bộ dữ liệu`.
  - Đạt `100%` trên fixture 2 thí nghiệm cùng câu (`MethodA was evaluated on DatasetX, while MethodB was evaluated on DatasetY`) trong `tests/test_asia_v7.py`.
  - Kết quả `Evaluated-With` cục bộ: `dev` `TP=5, FP=15, FN=68 (P=0,2500, F1=0,1075)`; `test` `TP=1, FP=15, FN=129 (P=0,0625, F1=0,0137)`; `test_ood` `TP=0, FP=0, FN=48` (giảm `FP` từ `145` trên `test` và `21` trên `test_ood` xuống `15` và `0`, nhưng chưa cải thiện được `F1` do thiếu verifier).
- **Cơ chế dừng 429 & checkpoint (`verifier_checkpoint.json`)**:
  - Kiểm thử fake 429 client trong `tests/test_asia_v7.py` xác nhận phát sinh **đúng 1 lượt gọi** rồi dừng ngay (`blocked_rate_limit=1`).
  - Thử thăm dò thật 2 request trên `dev` với `liquid/lfm-3-1.7b:free`: gặp `HTTP 429` ở ngay lượt đầu tiên (`attempted=1, blocked_rate_limit=1, pending=3, cohort_score_ready=False`).
- **Cổng tạo `v7/relations_graph/`**: **Chưa chạy** (chưa qua cổng cải thiện cả `precision` và `F1` `Evaluated-With` trên `test`/`test_ood` do API miễn phí đang bị giới hạn `HTTP 429`).
