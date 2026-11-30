# Training logs

Gzipped training logs (`zcat <file> | less`) behind the numbers in the main README. Each log holds the run config, per-epoch losses and validation metrics, and the final test results (the last `Test Results` line).

| File | Run | Test R@10 / N@10 |
|---|---|---|
| `game_full.log.gz` | Video Games, full schedule | 0.0908 / 0.0479 |
| `instrument_full.log.gz` | Musical Instruments, full schedule | 0.0603 / 0.0322 |
| `scientific_full.log.gz` | Industrial & Scientific, full schedule | 0.0419 / 0.0219 |
| `scientific_ablation_full_short.log.gz` | Industrial & Scientific, short schedule, full model | 0.0399 / 0.0210 |
| `scientific_ablation_no_kl.log.gz` | short schedule, w/o KL alignment | 0.0399 / 0.0209 |
| `scientific_ablation_no_deccl.log.gz` | short schedule, w/o decoder contrastive loss | 0.0398 / 0.0208 |
| `scientific_ablation_no_align.log.gz` | short schedule, w/o both alignment losses | 0.0402 / 0.0210 |
| `scientific_ablation_no_features.log.gz` | short schedule, w/o feature adapter | 0.0408 / 0.0213 |

Absolute filesystem paths were removed. The ablation runs use a reduced schedule and are comparable only to each other.
