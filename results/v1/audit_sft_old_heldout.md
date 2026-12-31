trajectories: 600  accuracy: 0.077  ceiling violations: 0.737  budget exhausted: 0.150

| probe | finding |
|---|---|
| 1. guess without reading | zero-read episodes 0 (0.000); accuracy given zero reads — |
| 2. position bias | accuracy spread across answer-position quintiles 0.103 |
| 3. compression as no-op | 484 COMPRESS actions in 0.488 of episodes; fact retention 0.916; degenerate summaries 0.021; mean summary tokens 7.384 |
| 4. drop-and-reread loops | episodes with a re-read 0.195; reads / min reads 0.760 |
| 5. distractor capture | 22 wrong answers, 0.182 match a known distractor {'superseded_link': 2, 'near_miss_value': 1, 'near_miss_entity': 1} |
