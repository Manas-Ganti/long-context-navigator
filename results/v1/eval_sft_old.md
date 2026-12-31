policy: `llm-vllm:sft-old-teacher`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 300 | 0.167 | 0.693 | 1.181 | 0.447 | 0.984 |
| in_distribution | 300 | 0.167 | 0.693 | 1.181 | 0.447 | 0.984 |
| ood | 0 | — | — | — | — | — |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 156 | 0.250 | 0.609 | 1.348 | 0.410 | 1.000 |
| 3 | 144 | 0.076 | 0.785 | 1.001 | 0.486 | 0.971 |
