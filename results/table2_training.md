| Item | Value |
|---|---:|
| Trainable parameters | 46,982 |
| Initial training loss | 1.8049 |
| Best epoch (lowest validation loss) | 8 |
| Training / validation loss at best epoch | 0.1166 / 0.1092 |
| Validation accuracy at best epoch | 0.9630 |
| Training time and hardware | 14.0 minutes, CPU |

The values above are copied from the retained `results/table2_training.txt` run summary. The old epoch-by-epoch log and training-curve image in the archive did not agree with this checkpoint, so they were not kept as if they belonged to this run. Run `python src/train.py` to generate a new epoch log in the terminal and `results/training_curves.png` from a fresh training run.
