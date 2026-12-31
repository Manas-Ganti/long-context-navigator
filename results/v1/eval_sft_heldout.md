policy: `llm-vllm:sft-qwen2.5-7b-instruct`  (trained on n_hops <= 3)

| split | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| overall | 600 | 0.418 | 0.013 | 1.912 | 0.928 | 0.814 |
| in_distribution | 300 | 0.747 | 0.000 | 1.538 | 0.923 | 0.981 |
| ood | 300 | 0.090 | 0.027 | 2.285 | 0.933 | 0.729 |

| n_hops | n | accuracy | ceiling_violation_rate | steps_over_min | compress_usage | fact_retention |
|---|---|---|---|---|---|---|
| 2 | 126 | 0.786 | 0.000 | 1.544 | 0.889 | 1.000 |
| 3 | 174 | 0.718 | 0.000 | 1.534 | 0.948 | 0.975 |
| 4 (OOD) | 159 | 0.126 | 0.019 | 2.431 | 0.962 | 0.806 |
| 5 (OOD) | 141 | 0.050 | 0.035 | 2.120 | 0.901 | 0.653 |
