| baseline | mode | accuracy | by n_hops |
|---|---|---|---|
| no-read (fixed guess) | mechanical | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| no-read chance level (1/candidates) | mechanical | 0.017 | 2: 0.017, 3: 0.017, 4: 0.017, 5: 0.017 |
| single-chunk oracle (expected, guess within chunk) | mechanical | 0.183 | 2: 0.193, 3: 0.184, 4: 0.179, 5: 0.176 |
| single-chunk by question overlap (contains answer?) | mechanical | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| full-document oracle (mechanical reader) | mechanical | 1.000 | 2: 1.000, 3: 1.000, 4: 1.000, 5: 1.000 |
| no-read (abstain 0.94, distractor 0.00) | LLM, answer-only | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| single-chunk (abstain 0.76, distractor 0.23) | LLM, answer-only | 0.012 | 2: 0.000, 3: 0.006, 4: 0.031, 5: 0.007 |
| full-document (abstain 0.07, distractor 0.47) | LLM, answer-only | 0.287 | 2: 0.611, 3: 0.167, 4: 0.233, 5: 0.206 |
