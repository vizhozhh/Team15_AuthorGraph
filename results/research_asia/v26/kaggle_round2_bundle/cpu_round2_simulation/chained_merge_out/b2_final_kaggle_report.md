# B2 Kaggle Repair Merge Report

- Base ZIP: `btl_qwen35_results.zip` (`1147` valid, digest preserved: `True`)
- Repair ZIP(s): `btl_qwen35_v24-repair_results.zip`, `btl_qwen35_v26-repair_results.zip` (`model=Qwen/Qwen3.5-9B`, `repaired=52`, rounds: btl_qwen35_v24-repair_results.zip: +48; btl_qwen35_v26-repair_results.zip: +4)
- Merged Total Valid: `1199` · Remaining Rejected: `319`

| Task | Label | Base F1 (strict) | Merged F1 (strict) | Filtered F1 (strict) | From Base | From Repair | Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| scier_test | Evaluated-With | 0.0783 | 0.0955 | 0.0962 | 578 | 37 | False |
| scier_test | Used-For | 0.0804 | 0.0895 | 0.0895 | 578 | 37 | False |
| scier_test_ood | Evaluated-With | 0.2105 | 0.2264 | 0.2286 | 505 | 12 | False |
| scier_test_ood | Used-For | 0.0216 | 0.0213 | 0.0213 | 505 | 12 | False |
| asia | EVALUATED_ON | 0.2909 | 0.2909 | 0.4571 | 64 | 3 | False |
