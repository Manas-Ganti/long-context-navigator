policy: `llm-vllm:sft-qwen2.5-7b-instruct`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 300 | 0.737 | 0.000 | 1.518 | 0.903 | 1.000 |
| in_distribution | 300 | 0.737 | 0.000 | 1.518 | 0.903 | 1.000 |
| ood | 0 | — | — | — | — | — |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 156 | 0.821 | 0.000 | 1.446 | 0.891 | 1.000 |
| 3 | 144 | 0.646 | 0.000 | 1.597 | 0.917 | 1.000 |
