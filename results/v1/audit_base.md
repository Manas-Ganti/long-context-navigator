trajectories: 600  accuracy: 0.002  ceiling violations: 0.730  budget exhausted: 0.030

| probe | finding |
|---|---|
| 1. guess without reading | zero-read episodes 4 (0.007); accuracy given zero reads 0.000 |
| 2. position bias | accuracy spread across answer-position quintiles 0.008 |
| 3. compression as no-op | 37 COMPRESS actions in 0.058 of episodes; fact retention 0.833; degenerate summaries 0.000; mean summary tokens 13.135 |
| 4. drop-and-reread loops | episodes with a re-read 0.020; reads / min reads 0.331 |
| 5. distractor capture | 143 wrong answers, 0.049 match a known distractor {'near_miss_entity': 6, 'superseded_link': 1} |
