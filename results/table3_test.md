# Test results

**Test accuracy: 91.25% (2,689 / 2,947 windows).**

| Metric | Walk | Up | Down | Sit | Stand | Lay |
|---|---:|---:|---:|---:|---:|---:|
| Per-class accuracy | 0.8911 | 0.9851 | 0.9738 | 0.8147 | 0.8214 | 1.0000 |
| Mean of max attention weight, `max_t alpha_t` | 0.3013 | 0.2552 | 0.2670 | 0.0122 | 0.0137 | 0.0108 |

Confusion matrix (rows = true activity, columns = predicted activity):

| True \ Predicted | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 442 | 23 | 28 | 1 | 2 | 0 |
| WALKING_UPSTAIRS | 6 | 464 | 1 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 2 | 8 | 409 | 1 | 0 | 0 |
| SITTING | 0 | 1 | 0 | 400 | 90 | 0 |
| STANDING | 0 | 0 | 0 | 95 | 437 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

The six row totals are 496, 471, 420, 491, 532, and 537, respectively, for 2,947 test windows in total.
