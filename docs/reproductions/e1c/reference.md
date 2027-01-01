The last batch contained seven “no” labels and one “yes”. Test whether balancing every batch restores learning. Group complete matched training pairs in order of first appearance, keeping the rows of each pair in file order. Two pairs fill each batch of 16 and one fills the last eight. Repeat the two epochs from initialization on seeds 37 through 46. Keep optimizer, 168 updates, all 70,192 input bytes and CPU precision fixed. Record padding changes. Compare against the original final training accuracy on the same rows and count constant predictors. Require a mean paired gain of at least five training points with both answer classes emitted on all ten seeds before trying this order on validation. Report per-seed differences and sample SD. No search. Budget five CPU minutes and 4 GiB. This changes order and within-batch family correlations as well as label balance.

**Balancing the batches restored both answers on all ten seeds.** All ten improved on 668/1,336. The new mean training accuracy was 52.55%, a paired gain of 2.55 percentage points (sample SD 1.55). This misses the five-point criterion. We did not evaluate this ordering on validation. Training scores cannot distinguish learning graph structure from fitting the particular labels.

| Seed | Correct of 1,336 | Predicted no | Predicted yes | Gain in points |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 706 | 300 | 1,036 | +2.84 |
| 38 | 729 | 749 | 587 | +4.57 |
| 39 | 723 | 617 | 719 | +4.12 |
| 40 | 696 | 786 | 550 | +2.10 |
| 41 | 720 | 648 | 688 | +3.89 |
| 42 | 713 | 981 | 355 | +3.37 |
| 43 | 669 | 373 | 963 | +0.07 |
| 44 | 671 | 175 | 1,161 | +0.22 |
| 45 | 703 | 643 | 693 | +2.62 |
| 46 | 691 | 933 | 403 | +1.72 |

The [repeat](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/168ea3b9f57b1a9503e33d4098b1dc82930cbacb) used 1,312 padding positions per fit versus 1,952 originally. Shorter padded batches reduce dense work. The ten fits and prediction counts took 31.52 seconds and 393 MiB. No learning rate, seed or checkpoint search.
