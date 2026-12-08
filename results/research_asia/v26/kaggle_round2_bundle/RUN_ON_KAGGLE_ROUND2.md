# Chạy vòng 2 (323 ID còn lại) trên Kaggle GPU T4

## Bước 1 — Tải bộ dữ liệu vòng 2 lên Kaggle Dataset
- Tạo một Dataset riêng tư trên Kaggle (hoặc tạo New Version cho dataset cũ) chứa đúng 2 tệp trong `kaggle_dataset_upload/`: `btl_qwen35_inputs.zip` và `rejected_323_manifest.jsonl`.

## Bước 2 — Chạy Notebook vòng 2 trên Kaggle GPU
- Import `BTL_Qwen35_Repair_Round2_v26.ipynb` vào Kaggle Notebook.
- Gắn Dataset vừa tạo qua **Add Input**.
- Chọn **GPU T4** (hoặc **T4 x2**) và bật **Internet**.
- Nhấn **Run All** (không cần sửa ô nào: tự chọn `rejected_323_manifest.jsonl`, dùng `repair_mode=True` giữ từng quan hệ/quote hợp lệ và prompt few-shot mới, xuất `btl_qwen35_v26-repair_results.zip`).
- Tải **`btl_qwen35_v26-repair_results.zip`** về thư mục gốc dự án.

## Bước 3 — Gộp nối tiếp Vòng 1 + Vòng 2 trên máy cục bộ
```bash
.venv/bin/python -m scripts.finalize_kaggle_b2 \
  --repair-zip btl_qwen35_v24-repair_results.zip \
  --repair-zip btl_qwen35_v26-repair_results.zip
```
