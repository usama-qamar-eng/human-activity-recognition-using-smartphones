# Reproducibility and retained checkpoint

The uploaded archive contained several incompatible snapshots of the experiment:

- `results/model.pt` produced 91.25% test accuracy when evaluated with the repository's `src/test_model.py` implementation.
- The separate `results/best_model.pt` produced 90.02% test accuracy and matched a different, older Markdown results table.
- The older `test_log.txt` quoted 91.99%, but that confusion matrix did not match either checkpoint.
- The old `train_log.txt`, `training_curves.png` and Markdown training summary did not form one consistent run with the app's checkpoint.

To avoid presenting mixed metrics, I retained `results/model.pt` as the canonical checkpoint because both `src/test_model.py` and `app/app.py` load this exact file. I re-ran the testing script and regenerated the confusion matrix, attention plots, `table3_test.txt` and `test_log.txt` from it. The accompanying `table3_test.md` and `analysis.md` use those same predictions.

The retained `table2_training.txt` summary reports 46,982 parameters, initial training loss 1.8049, best epoch 8, training/validation loss 0.1166/0.1092, validation accuracy 0.9630, and 14.0 minutes on CPU. The checkpoint does not contain the full optimiser history, so I cannot independently reconstruct its per-epoch training log from the weights alone.

I excluded the unmatched older checkpoint and unmatched training log/curve instead of claiming that they describe the retained model. To generate a new matched training run, execute:

```bash
python -u src/train.py 2>&1 | tee results/train_log.txt
python src/test_model.py
```

That will overwrite `results/model.pt` with a newly selected checkpoint, create a new `results/training_curves.png`, and regenerate the test metrics and attention figures for that run. The scores may differ slightly from the retained checkpoint.
