| baseline | mode | accuracy | by n_hops |
|---|---|---|---|
| no-read (fixed guess) | mechanical | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| no-read chance level (1/candidates) | mechanical | 0.017 | 2: 0.017, 3: 0.017, 4: 0.017, 5: 0.017 |
| single-chunk oracle (expected, guess within chunk) | mechanical | 0.183 | 2: 0.193, 3: 0.184, 4: 0.179, 5: 0.176 |
| single-chunk by question overlap (contains answer?) | mechanical | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| full-document oracle (mechanical reader) | mechanical | 1.000 | 2: 1.000, 3: 1.000, 4: 1.000, 5: 1.000 |
| no-read (abstain 0.83, distractor 0.00) | LLM, reasoning | 0.000 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.000 |
| single-chunk (abstain 0.97, distractor 0.03) | LLM, reasoning | 0.007 | 2: 0.000, 3: 0.000, 4: 0.000, 5: 0.028 |
| full-document (abstain 0.01, distractor 0.15) | LLM, reasoning | 0.803 | 2: 0.944, 3: 0.948, 4: 0.748, 5: 0.560 |
