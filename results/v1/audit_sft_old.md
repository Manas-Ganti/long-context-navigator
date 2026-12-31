trajectories: 300  accuracy: 0.167  ceiling violations: 0.693  budget exhausted: 0.097

| probe | finding |
|---|---|
| 1. guess without reading | zero-read episodes 0 (0.000); accuracy given zero reads — |
| 2. position bias | accuracy spread across answer-position quintiles 0.110 |
| 3. compression as no-op | 171 COMPRESS actions in 0.447 of episodes; fact retention 0.984; degenerate summaries 0.012; mean summary tokens 6.836 |
| 4. drop-and-reread loops | episodes with a re-read 0.190; reads / min reads 0.979 |
| 5. distractor capture | 13 wrong answers, 0.077 match a known distractor {'near_miss_value': 1} |
