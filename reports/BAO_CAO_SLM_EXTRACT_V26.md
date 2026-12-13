# B2 Kaggle Repair Merge Report

- Base ZIP: `btl_qwen35_results.zip` (`1147` valid, digest preserved: `True`)
- Repair ZIP(s): `btl_qwen35_v24-repair_results.zip`, `btl_qwen35_v26-repair_results.zip` (`model=Qwen/Qwen3.5-9B`, `repaired=363`, rounds: btl_qwen35_v24-repair_results.zip: +48; btl_qwen35_v26-repair_results.zip: +315)
- Merged Total Valid: `1510` · Remaining Rejected: `8`

| Task | Label | Base F1 (strict) | Merged F1 (strict) | Filtered F1 (strict) | From Base | From Repair | Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| scier_test | Evaluated-With | 0.0783 | 0.1597 | 0.1603 | 578 | 269 | False |
| scier_test | Used-For | 0.0804 | 0.1333 | 0.1333 | 578 | 269 | False |
| scier_test_ood | Evaluated-With | 0.2105 | 0.2166 | 0.2179 | 505 | 74 | False |
| scier_test_ood | Used-For | 0.0216 | 0.0603 | 0.0603 | 505 | 74 | False |
| asia | EVALUATED_ON | 0.2909 | 0.3509 | 0.5405 | 64 | 20 | True |

Bản ZIP đầu vào đi kèm bản Public che một địa chỉ liên hệ trong tập train SciER. Manifest ghi SHA256 trước và sau khi che. Kết quả Kaggle trong bảng được lưu từ lần chạy trên dữ liệu gốc.
