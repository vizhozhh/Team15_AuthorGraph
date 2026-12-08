# B2 Kaggle Repair Merge Report

- Base ZIP: `btl_qwen35_results.zip` (`1147` valid, digest preserved: `True`)
- Repair ZIP: `btl_qwen35_v24-repair_results.zip` (`model=Qwen/Qwen3.5-9B`, `repaired=3`)
- Merged Total Valid: `1150`

| Task | Label | Base F1 (strict) | Merged F1 (strict) | Filtered F1 (strict) | From Base | From Repair | Ready |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| scier_test | Evaluated-With | 0.0783 | 0.0783 | 0.0789 | 578 | 1 | False |
| scier_test | Used-For | 0.0804 | 0.0804 | 0.0804 | 578 | 1 | False |
| scier_test_ood | Evaluated-With | 0.2105 | 0.2105 | 0.2128 | 505 | 0 | False |
| scier_test_ood | Used-For | 0.0216 | 0.0216 | 0.0216 | 505 | 0 | False |
| asia | EVALUATED_ON | 0.2909 | 0.3214 | 0.5000 | 64 | 2 | False |
