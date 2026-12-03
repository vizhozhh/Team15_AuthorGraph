# Báo cáo Nghiệm thu GraphRAG & Hệ thống v13

## 1. Bước 0 — Khóa mốc và tái hiện ca đỏ
- Khóa hash baseline v5/v7, OpenAlex cache, manifest/ledger/blocks v12 và ZIP đầu vào Kaggle tại [baseline_manifest.json](baseline_manifest.json) (Python `3.14.5`).
- Lưu 3 probe tái hiện lỗi trước sửa tại [audit/before.jsonl](audit/before.jsonl) (`P1_array_manifest` gây `AttributeError`, `P2_fake_dom_cell` nhận `S5.FAKE`, `P3_empty_ledger` rơi sang tìm bài phổ thông trả 8 nguồn).

---

## 2. P0-A — Đường nạp chung, Xác minh tới ô bảng & Vô hiệu cache Streamlit
1. **Đường nạp & kiểm chứng manifest/bundle dùng chung** ([rag.py](../../../research_graph/rag.py), [__main__.py](../../../research_graph/__main__.py), [app.py](../../../app.py)):
   - `resolve_default_experiment_manifest()` và `compute_bundle_fingerprint()` dùng chung cho CLI và Streamlit.
   - Kiểm tra schema object (`exp-manifest-v1`), các trường SHA-256 bắt buộc (`kg_sha256`, `ledger_sha256`, `blocks_sha256`), phân biệt rõ 5 trạng thái: `absent`, `invalid`, `hash_mismatch`, `empty_valid`, `loaded`.
   - Đối chiếu từng event với `blocks.jsonl`: kiểm tra `paper_id`, `arxiv_version`, `source_sha256`, `dom_id`, `row_id`, `cell_id` và `cell_value` (bảng) hoặc `quote`/`start:end` (đoạn văn); loại bỏ ngay các event sai vị trí như `S5.FAKE/r9999:c9999` kể cả khi hash file được tính lại.
   - Khi lớp HTML ở trạng thái `empty_valid`, `invalid`, `hash_mismatch` hoặc `absent`, các câu hỏi đánh giá cặp thực nghiệm trả `insufficient_evidence` (0 nguồn) trong khi truy vấn KG cấu trúc (`Xu hướng cs.IR năm 2024?` = 55 bài) vẫn hoạt động bình thường.
2. **Streamlit Cache & Link nguồn theo phiên bản** ([app.py](../../../app.py)):
   - `load_engine()` và `_ui_state` khóa theo fingerprint của cả KG lẫn `manifest + ledger + blocks`; khi file ledger/blocks đổi trong cùng phiên `AppTest`, kết quả cũ bị vô hiệu hóa và lượt gửi mới báo `hash_mismatch` với 0 event.
   - Hiển thị link arXiv HTML kèm phiên bản và DOM fragment (`https://arxiv.org/html/2407.10112v1#S5.T1`) cùng giá trị chuẩn hóa gọn trên giao diện (giữ nguyên giá trị thô trong JSON).

---

## 3. P0-B — Sửa hợp đồng ZIP Kaggle (`btl-qwen35-results-v1`)
- [import_kaggle_qwen35.py](../../../scripts/import_kaggle_qwen35.py):
  - Hỗ trợ đầy đủ hợp đồng `btl-qwen35-results-v1` của notebook (`selected_ids`, `predictions_<split>.jsonl`, checkpoint key `scier/<id>` và `asia/<id>` cho `dev`, `test`, `test_ood`, `asia84`), chuẩn hóa danh sách dataset ở nhánh châu Á và đọc điểm từ `strict.by_label` (SciER) / `strict` (Asia).
  - Từ chối split lạ hoặc manifest rỗng; bảo toàn `valid []` và phân biệt `valid`/`pending`/`invalid`/`oom`/`prompt_too_long`.
  - Đã kiểm chứng trên **fixture ZIP CPU** sinh từ đúng input bundle (`test_p0b_kaggle_zip_importer_notebook_contract`): nhận đủ `scier_test` (`valid=1, pending=1`) và `asia` (`valid=1`), xuất `comparison.csv` đầy đủ.
  - **Trạng thái GPU thật**: *Đạt fixture CPU / chờ file ZIP GPU đã xác thực từ Kaggle*.

---

## 4. P1 — Đọc DOM HTML độc lập bằng `lxml` & Mutation Tests
- [run_v13_html_eval.py](../../../scripts/run_v13_html_eval.py) dùng `lxml.html` (độc lập với `_ArxivHTMLParser`) trên 24 file HTML cache (`sha_verified_files = 24/24`):
  - Khóa **169 bản ghi oracle** từ bảng kết quả (xác nhận `2407.10112v1` `S5.T1`: MovieLens `S5.T1.2.21.2` = `75.44(0.05)`, Taobao `S5.T1.2.42.2` = `61.58(0.03)`).
  - Chia theo `paper_id` hash (`2` bài dev: `2311.10501`, `2406.08827`; `3` bài holdout: `2407.10112`, `2507.04651`, `2509.20904`; tổng `99` ca — kích thước pilot dưới 6 bài holdout do số bài có bảng kết quả đáp ứng đủ điều kiện DOM trong 24 file cache):
    - **`paper_hit@3 = 0.9192`**
    - **`event_anchor_hit@3 = 0.5253`** (`dev = 0.1842`, `holdout = 0.7377`)
  - **4/4 mutation HTML** (`HTML_M1_wrong_cell`, `HTML_M2_wrong_version`, `HTML_M3_right_paper_wrong_block`, `HTML_M4_right_anchor_wrong_method`) đều bị bắt ([lxml_eval_summary.json](experiment_evidence/lxml_eval_summary.json)).

---

## 5. P2 — Kiểm thử di động & Toàn bộ Suite
- Đã kiểm thử chạy từ CWD khác trong thư mục có khoảng trắng (`"demo copy with spaces"`) trên cả v5 và v7 ([test_asia_v13.py](../../../tests/test_asia_v13.py)).
- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`: **`218 passed in 79.87s`** ([pytest.log](pytest.log)).
