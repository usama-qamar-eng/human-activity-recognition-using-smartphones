# Smartphone Human Activity Recognition with a BiLSTM and Temporal Attention

I built a recurrent neural network in PyTorch to recognise six human activities from raw smartphone accelerometer and gyroscope readings. The model reads one complete 2.56-second window and predicts WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING or LAYING.

The project implements the recurrent layers and temporal-attention mechanism directly from their equations. It does not use `nn.LSTM`, `nn.GRU`, `nn.RNN`, `nn.MultiheadAttention` or `torch.nn.functional.scaled_dot_product_attention`.

## Verified result

**91.25% test accuracy: 2,689 correct predictions from 2,947 windows belonging to nine unseen volunteers.** The saved checkpoint used by the test script and Streamlit app is `results/model.pt`.

| Activity | Per-class accuracy |
|---|---:|
| Walking | 89.11% |
| Walking upstairs | 98.51% |
| Walking downstairs | 97.38% |
| Sitting | 81.47% |
| Standing | 82.14% |
| Laying | 100.00% |

The most common confusion is between sitting and standing: 185 of the 258 errors belong to this pair. The attention plots show sharper weights for the three moving activities than for the still activities.

![Streamlit demo screenshot](results/frontend_screenshot.png)

## Dataset

I used the UCI **Human Activity Recognition Using Smartphones** dataset. It contains 30 volunteers, six activities and raw inertial signals sampled at 50 Hz. Each model input has shape `(128, 9)`.

Download the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Extract the downloaded archive into `data/`. If the download contains `UCI HAR Dataset.zip`, extract that archive inside `data/` as well. The loader searches for the `train/Inertial Signals/` and `test/Inertial Signals/` folders.

The dataset is not committed to GitHub. The `data/` directory is excluded in `.gitignore`.

## Data split and preparation

I used a person-based validation split with volunteers `[3, 15, 25, 30]` reserved for validation. The resulting split is:

| Split | Volunteers | Windows |
|---|---:|---:|
| Train | 17 | 5,891 |
| Validation | 4 | 1,461 |
| Test | 9 | 2,947 |

Each of the nine channels is standardised using the mean and standard deviation of the training windows only. The same values are then applied to validation and test data.

## Model

- Input: 128 time steps × 9 raw sensor channels.
- Hidden size: 64 in each LSTM direction.
- Layers: manually implemented LSTM cell, LSTM sequence layer, BiLSTM, temporal attention and linear classifier.
- Output: six activity logits and 128 attention weights.
- Trainable parameters: 46,982.

## Environment setup

```bash
pip install -r requirements.txt
```

Run commands from the repository root.

## Run the project

```bash
# 1. Check that the UCI data is in data/
python src/load_data.py

# 2. Plot one raw window per activity
python src/plot_windows.py

# 3. Prepare the person-based split and print data statistics
python src/prepare.py

# 4. Check the model parameter count and layer shapes
python src/model.py
python src/layers.py

# 5. Train for 30 epochs; this writes results/model.pt and results/training_curves.png
python src/train.py

# 6. Evaluate the saved model and regenerate the confusion/attention figures
python src/test_model.py

# 7. Launch the interactive demo
streamlit run app/app.py
```

To keep a text copy of the per-epoch training output, use:

```bash
python -u src/train.py 2>&1 | tee results/train_log.txt
```

The training script saves the state from the epoch with the lowest validation loss to `results/model.pt`. The testing script and the Streamlit application both load this same file.

## Streamlit demo

The app supports two input modes:

1. **Test window:** select a window from the UCI test set.
2. **Upload CSV:** upload a headerless CSV with exactly 128 rows and 9 columns in this order: `body_acc_x`, `body_acc_y`, `body_acc_z`, `body_gyro_x`, `body_gyro_y`, `body_gyro_z`, `total_acc_x`, `total_acc_y`, `total_acc_z`.

The app displays the sensor signals, predicted activity, probabilities for all six classes and attention weights over time. Uploaded values must be raw sensor readings in the dataset's original units; the app applies the saved training-set standardisation statistics.

## Repository layout

| Path | Purpose |
|---|---|
| `data/` | Local UCI dataset (not committed) |
| `src/load_data.py` | Load the nine raw sensor channels |
| `src/plot_windows.py` | Plot one window per activity |
| `src/prepare.py` | Relabel, split by volunteer, standardise and create tensors |
| `src/layers.py` | RNNCell, LSTMCell, LSTM, BiLSTM and Attention |
| `src/model.py` | Full HARNet model |
| `src/train.py` | Training loop, validation, clipping and checkpoint saving |
| `src/metrics.py` | Accuracy, confusion matrix and per-class accuracy |
| `src/test_model.py` | Test metrics and attention visualisations |
| `app/app.py` | Streamlit front end |
| `results/` | Checkpoint, tables, plots, logs and analysis |

## Results and analysis

- [Data preparation results](results/table1_data.md)
- [Network and training summary](results/table2_training.md)
- [Test results and confusion matrix](results/table3_test.md)
- [Answers to the six analysis questions](results/analysis.md)
- [Reproducibility notes](results/REPRODUCIBILITY_NOTES.md)

