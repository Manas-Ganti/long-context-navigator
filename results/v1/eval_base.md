policy: `llm-vllm:Qwen2.5-7B-Instruct`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 600 | 0.002 | 0.730 | 0.631 | 0.058 | 0.833 |
| in_distribution | 300 | 0.003 | 0.600 | 0.737 | 0.077 | 0.778 |
| ood | 300 | 0.000 | 0.860 | 0.525 | 0.040 | 0.917 |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 126 | 0.008 | 0.508 | 0.738 | 0.071 | 1.000 |
| 3 | 174 | 0.000 | 0.667 | 0.736 | 0.080 | 0.636 |
| 4 (OOD) | 159 | 0.000 | 0.799 | 0.585 | 0.057 | 0.900 |
| 5 (OOD) | 141 | 0.000 | 0.929 | 0.457 | 0.021 | 1.000 |
