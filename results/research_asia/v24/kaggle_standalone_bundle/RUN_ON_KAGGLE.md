# Chạy độc lập Nhánh B2 trên Kaggle GPU T4

## Bước 1 — Tải bộ dữ liệu lên Kaggle Dataset
- Nén hoặc tải toàn bộ thư mục `kaggle_dataset_upload/` (chứa `btl_qwen35_inputs.zip` 812 KB và `rejected_371_manifest.jsonl` 371 ID) thành một Dataset riêng tư trên Kaggle (ví dụ `btl-qwen35-repair-bundle`).

## Bước 2 — Chạy Notebook Standalone trên Kaggle GPU
- Import `BTL_Qwen35_Repair_Standalone.ipynb` vào Kaggle Notebook.
- Gắn Dataset vừa tạo qua **Add Input**.
- Trong Settings: chọn Accelerator **GPU T4** (hoặc **GPU T4 x2**) và bật **Internet**.
- Nhấn **Run All** (không cần sửa bất kỳ cell nào: notebook tự động tìm `btl_qwen35_inputs.zip` và `rejected_371_manifest.jsonl` trong `/kaggle/input`, chạy `RUN_MODE='repair'`, `batch=1`, `max_new_tokens=1024`, `repair_mode=True`).
- Khi chạy xong, tải tệp Output **`btl_qwen35_v24-repair_results.zip`** về máy.

## Bước 3 — Gộp & nghiệm thu F1 cuối trên máy cục bộ
```bash
.venv/bin/python -m scripts.finalize_kaggle_b2 --repair-zip ~/Downloads/btl_qwen35_v24-repair_results.zip
```
