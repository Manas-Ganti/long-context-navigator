trajectories: 600  accuracy: 0.418  ceiling violations: 0.013  budget exhausted: 0.468

| probe | finding |
|---|---|
| 1. guess without reading | zero-read episodes 0 (0.000); accuracy given zero reads — |
| 2. position bias | accuracy spread across answer-position quintiles 0.052 |
| 3. compression as no-op | 3029 COMPRESS actions in 0.928 of episodes; fact retention 0.814; degenerate summaries 0.000; mean summary tokens 10.389 |
| 4. drop-and-reread loops | episodes with a re-read 0.568; reads / min reads 1.902 |
| 5. distractor capture | 60 wrong answers, 0.167 match a known distractor {'near_miss_value': 5, 'superseded_value': 1, 'superseded_link': 1, 'near_miss_entity': 3} |
