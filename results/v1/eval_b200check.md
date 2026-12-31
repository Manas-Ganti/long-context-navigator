policy: `llm-vllm:Qwen2.5-7B-Instruct`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 8 | 0.000 | 0.750 | 0.635 | 0.125 | 0.000 |
| in_distribution | 8 | 0.000 | 0.750 | 0.635 | 0.125 | 0.000 |
| ood | 0 | — | — | — | — | — |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 3 | 0.000 | 1.000 | 0.750 | 0.000 | — |
| 3 | 5 | 0.000 | 0.600 | 0.567 | 0.200 | 0.000 |
