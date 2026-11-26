# Task 6: Analysis

All classification and attention numbers below were recomputed with the retained `results/model.pt` checkpoint using `src/test_model.py`. Signal statistics were computed from the raw UCI windows. The results describe this checkpoint, not an average across runs.

## 6.1 Why validate by person rather than by random windows?

I used a person-based validation split because neighbouring windows overlap by 50%. In the training file, 6,752 of the 7,351 consecutive window pairs share exactly 64 of their 128 samples. A random window split could therefore place one window in training and a nearly duplicated neighbour in validation. The validation score would then partly measure whether the model recognised samples it had effectively already seen.

The person split also tests whether the model generalises to people whose movement patterns and phone placement it has not seen. Volunteers 3, 15, 25 and 30 form the validation group. This leaves 17 volunteers and 5,891 windows for training, 4 volunteers and 1,461 windows for validation, and 9 separate volunteers and 2,947 windows for testing. I standardised every channel using only the training windows, then applied those same means and standard deviations to validation and test data.

## 6.2 Which two activities are confused most often, and why?

SITTING and STANDING are the most confused pair. The model predicts 90 sitting windows as standing and 95 standing windows as sitting. Together, these 185 mistakes account for 71.7% of all 258 test errors. The four test volunteers 2, 4, 9 and 10 account for 168 of these 185 sitting/standing mix-ups, which suggests that posture and phone-placement differences between people matter.

The raw signal statistics help explain the difficulty. In both postures, body acceleration and gyroscope movement are small. The average within-window body-acceleration standard deviation is about 0.0114 g for sitting and 0.0123 g for standing, compared with about 0.1696–0.2136 g for the three walking activities. The phone is worn near the waist, so the two still postures can produce similar motion signals. Their gravity directions differ slightly, but the distributions overlap across people and windows. That makes the boundary between sitting and standing less clear than the boundary between moving and still activities.

## 6.3 Which of the nine signals makes LAYING easy to recognise?

The most useful physical clue is in `total_acc`, which includes gravity. In the test windows, the average total-acceleration vector is approximately (0.973, 0.091, 0.126) g for sitting and (1.003, -0.171, 0.016) g for standing. For laying it is approximately (0.061, 0.611, 0.489) g. When the person lies down, the phone orientation changes, so gravity is distributed differently across the phone axes. `body_acc` has gravity removed and therefore cannot provide this static orientation clue as directly.

The retained checkpoint correctly classifies all 537 LAYING test windows. These signal averages explain why the class can be separated in this dataset, but they do not prove that the trained model relies only on `total_acc`. A channel-ablation experiment would be needed to measure each signal's causal contribution.

## 6.4 Is attention more peaked for moving or still activities?

Attention is much more peaked for the moving activities. The mean of each window's maximum attention weight is 0.3013 for WALKING, 0.2552 for WALKING_UPSTAIRS and 0.2670 for WALKING_DOWNSTAIRS. For the still activities it is 0.0122 for SITTING, 0.0137 for STANDING and 0.0108 for LAYING. Uniform attention over 128 steps would assign 1/128, or about 0.0078, to each time step.

The example plots show narrow attention peaks for walking, while the still-activity weights are much closer to a flat distribution. A reasonable interpretation is that a walking window contains short events such as step impacts, while a still window contains posture information across much of its duration. Attention shows where the network pools information; it does not prove that those moments caused the prediction.

In the average attention curves, the first 10 steps have mean weight about 0.0048, the last 10 about 0.0037, and the middle 108 steps about 0.0085. I observed this edge pattern but did not run an experiment to establish its cause.

## 6.5 Why is a bidirectional LSTM allowed here?

The model classifies a complete 2.56-second window. I have all 128 samples before I ask the model for its activity label, so reading the same window forwards and backwards does not expose information that is unavailable at prediction time. It does mean that I must wait until the window is complete before producing the result.

A bidirectional model would not be appropriate for a task that must predict a future value or emit an answer before the full input arrives. For example, a next-word model cannot look at future words, and a real-time system with strict low-latency requirements may not be able to wait for the entire window.

## 6.6 Why does an LSTM preserve information better than a plain RNN, and what does gradient clipping protect against?

A plain RNN repeatedly applies a transformation such as `h_t = tanh(W x_t + U h_(t-1) + b)`. During backpropagation through 128 time steps, gradients are multiplied through many recurrent transformations. If those multiplications repeatedly shrink the gradient, earlier time steps receive very little learning signal; this is the vanishing-gradient problem. If they repeatedly amplify it, gradients can become extremely large; this is the exploding-gradient problem.

The LSTM adds a cell state with the update `c_t = f_t * c_(t-1) + i_t * g_t`. The forget gate `f_t` controls how much previous cell information is retained. Its more direct additive path can preserve information and gradient over longer sequences than a plain recurrent state that is repeatedly passed through `tanh`.

I used gradient clipping with a total norm of 1.0. When the gradient norm exceeds this limit, the gradients are scaled down before the optimizer update. This helps prevent an unusually large gradient from causing an excessively large weight update. Clipping does not solve vanishing gradients.

## Reproducibility note

The archive contained several different checkpoint/result snapshots. I retained `results/model.pt` because it is the checkpoint loaded by both `src/test_model.py` and the Streamlit app, and its predictions reproduce the 91.25% result above. The alternative `best_model.pt` and several older logs/tables gave different metrics, so I excluded them from the canonical results. The original epoch-by-epoch log and training-curve image could not be matched confidently to this checkpoint; running `python src/train.py` regenerates a fresh curve and training summary. The retained training summary reports best epoch 8, training loss 0.1166, validation loss 0.1092, validation accuracy 0.9630, and 14.0 minutes on CPU.
