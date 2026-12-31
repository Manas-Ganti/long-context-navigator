policy: `llm-vllm:sft-old-teacher`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 600 | 0.077 | 0.737 | 1.132 | 0.488 | 0.916 |
| in_distribution | 300 | 0.150 | 0.690 | 1.223 | 0.430 | 0.985 |
| ood | 300 | 0.003 | 0.783 | 1.042 | 0.547 | 0.868 |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 126 | 0.246 | 0.587 | 1.379 | 0.389 | 1.000 |
| 3 | 174 | 0.080 | 0.764 | 1.110 | 0.460 | 0.978 |
| 4 (OOD) | 159 | 0.006 | 0.748 | 1.167 | 0.572 | 0.821 |
| 5 (OOD) | 141 | 0.000 | 0.823 | 0.901 | 0.518 | 0.945 |
