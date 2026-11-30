# Door-Knock Detection: Post-mortem

A CNN that looks at log-mel spectrograms from ESC-50 and answers one question: is this clip a wooden door knock, or is it one of the other 49 sounds? The run in the notebook does answer it. At the default cutoff it finds all 8 test knocks and also 11 clips that are not knocks. Precision there is 0.421. The cutoff saved with the weights is 3, which keeps all 8 knocks and leaves 2 false alarms, a precision of 0.800. Most of the earlier runs never got that far. The first convolution, the pooling stack, the data loader, and the loss each stopped a run before there was a score to read. This note is that record: what broke, what replaced it, and which of the printed numbers are a real score.

## What the project is

ESC-50 has 2,000 five-second clips, 40 per category, with no missing values. The label used here is binary: `is_knock` is true only for `door_wood_knock`. That leaves 40 knocks and 1,960 other clips (dogs, vacuums, thunderstorms, creaks, and the rest).

Each wav is turned into a log-mel spectrogram and saved as a PNG. A small CNN reads those images. The test set is never augmented, so the score is on real knocks only.

## The pipeline

1. Load `esc50.csv` and mark `door_wood_knock`.
2. Build a log-mel spectrogram for every clip and save it under `spectrograms/`.
3. Stratified 80/20 split (`random_state=42`): 1,600 train, 400 test. The train split has 32 knocks and 1,568 non-knocks. The test split has 8 knocks and 392 non-knocks.
4. Augment only the 32 training knocks, then train.
5. Score the test set, then sweep the decision threshold.

Spectrogram settings, chosen because a knock is a short, sharp hit and a linear spectrogram smears that:

- `MelSpectrogram`: `n_fft=512`, `hop_length=160`, `n_mels=64`, `f_min=50` (drops low room rumble), `f_max` at the Nyquist frequency
- `AmplitudeToDB(top_db=80)`
- Saved with `plt.imsave`, viridis colormap, low frequencies at the bottom

The viridis PNG is an RGB picture of one loudness value. The dataset loads it with `convert("RGB")` and resizes it to 64 by 862. A sample tensor is shaped `(3, 64, 862)`.

The network is four conv blocks (32, 64, 128, 256 filters, 3×3, batch norm, ReLU), three `MaxPool2d(2)`, then `AdaptiveAvgPool2d(1)`, flatten, and `Linear(256, 1)`. One logit per clip. Training uses AdamW at learning rate 0.001, batch size 16, 50 epochs, and `BCEWithLogitsLoss` with `pos_weight = n_neg / n_pos`. After augmentation that ratio is 1568 / 160, about 9.8.

## Class imbalance

An unweighted loss can look successful by saying "not a knock" every time. Accuracy would sit near 98% on the training split and still find zero knocks. Two things were used together, and neither one fully fixes the imbalance.

**Weighted loss.** A missed knock is multiplied by about 9.8, so it costs about as much as the non-knocks in the same proportion. This is the setting that trained the model in the notebook.

**Augmentation, training knocks only.** Four variants per knock, so 32 originals become 160:

| Time shift | Pitch |
| --- | --- |
| 0.5 s | +1 semitone |
| 0.5 s | −1 semitone |
| 1.0 s | +2 semitones |
| 1.0 s | −2 semitones |

`torch.roll` moves the hit to another moment in the 5-second clip. It is still a knock. A shift of 1–2 semitones is a slightly different surface, still a knock.

**Time stretch was considered and dropped.** A knock is a short transient. Stretching it turns the hit into a longer scrape, which is a different sound.

Copying the same 32 recordings four extra ways does not add new doors or new rooms. It mostly teaches the network those recordings. That limit is the two false alarms a stricter cutoff cannot drop without also dropping a knock.

## What broke, and what replaced it

Each of these stopped a run before there was a test score. None of them was a modeling choice that lost.

### The first convolution and the PNG did not agree

Training crashed with:

`expected input[16, 3, 64, 862] to have 1 channels, but got 3 channels`

The first layer was `Conv2d(1, 32, ...)`. `plt.imsave` with viridis writes three color channels. Two fixes both work:

- Load the PNG as grayscale (`convert("L")`) and keep a 1-channel first layer. The three colors are only a colormap of one loudness value, so grayscale gives the network the intensity directly.
- Keep the RGB file and set the first layer to `Conv2d(3, 32, ...)`.

The notebook uses the second. The first layer learns the colormap. Either one removes the crash. Mixing them fails the other way: a 3-channel layer on a grayscale image expects 3 channels and receives 1.

While that was open, the stack also had about ten pooling layers. A spectrogram is 64 pixels tall. `MaxPool2d(2)` halves both sides, so seven pools take the height to 0 and the next convolution has nothing to read. The stack was cut to three pools. Those leave an 8×107 map with 256 channels (the 256 is the filter count in `Conv2d(128, 256)`, not RGB and not the 0–255 color range). `AdaptiveAvgPool2d(1)` averages that map to 256 numbers, and `Linear(256, 1)` makes one knock score. `Conv2d(256, 1)` would still be an 8×107 map of local scores, which the loss cannot use.

The loss line `y.float().unsqueeze(1)` is required with this head. The loader gives labels shaped `(batch,)`. The linear layer returns `(batch, 1)`. The unsqueeze makes those shapes match, and `float()` is what `BCEWithLogitsLoss` wants.

### The data loader's worker processes died

A training run failed inside `DataLoader` with a multiprocessing queue timeout. Opening a single image in the main process worked, so the PNGs were fine. The crash was the background workers. Both loaders were set to `num_workers=0`. A batch then loads as `(16, 3, 64, 862)`.

### Weighted cross-entropy did not match a one-score network

The loss curve looked bad, so the loss was switched to weighted `CrossEntropyLoss` with a length-2 class weight. The last layer was still `Linear(256, 1)`, and PyTorch raised:

`weight tensor should be defined either for all 1 classes or no classes but got weight tensor of shape: [2]`

`CrossEntropyLoss` wants one score per class. The head was briefly changed to `Linear(256, 2)` so each image got a not-knock score and a knock score, with weights `1 / n_neg` and `1 / n_pos` and labels as `y.long()`.

That was then mixed back with binary cross-entropy. `pos_weight` was a length-2 vector while the model had gone back to one score, shape `(16, 1)`. The next error was:

`output with shape [16, 1] doesn't match the broadcast shape [16, 2]`

The setup that stuck is the original one-score head plus `BCEWithLogitsLoss(pos_weight=n_neg / n_pos)`. One positive weight, one logit. The two-class head is not in the notebook.

The jagged training curve looked like a broken model and was not one. Each point is one batch. The line falls from around 1 toward 0. A batch with a knock is multiplied by `pos_weight`, so it spikes and then the curve returns to the easy non-knock batches. A model that was failing would stay high. Reading the spikes as failure would have meant abandoning a run that was doing what the weight asked. By epoch 45 ordinary batches sit near 0.

## What the trained model actually does

The number that looks like a result and is not one is the training accuracy. The test loop calls `model.eval()`, so batch norm uses its running statistics, and a clip is a knock when the logit is greater than 0.

| | Count |
| --- | --- |
| True knocks found | 8 |
| False knocks | 11 |
| Missed knocks | 0 |
| True non-knocks | 381 |

Precision 0.421, recall 1.000, F1 0.593, accuracy 0.973.

Accuracy is the misleading number. 381 of 392 non-knocks are correct, so accuracy stays high while about two in five predicted knocks are real. Recall is perfect on these eight clips because the weighted loss makes a miss expensive.

The training printout from the same run is not a usable accuracy. Counts were added across all 50 epochs and then divided by the size of one epoch (1,728), which is why accuracy printed as **48.413**. The raw totals were 7,930 true knocks, 2,672 false knocks, 70 missed knocks, and 75,728 true non-knocks, with a printed precision of 0.748, recall of 0.991, and F1 of 0.853. Those totals are every batch the model saw while learning, including the augmented copies: 7,930 + 70 = 8,000, which is 160 × 50. Divided by all 50 epochs the rate is about 0.968, and that is still a training-set figure. The test table above is the one that counts.

## Threshold sweep

The test loop already calls `model.eval()`, so threshold 0 matches it: precision 0.421, 11 false knocks, 0 missed. Cutoffs are on the logit, not on a probability.

| Threshold | Precision | Recall | False knocks | Missed knocks |
| --- | --- | --- | --- | --- |
| 0 | 0.421 | 1.000 | 11 | 0 |
| 1 | 0.500 | 1.000 | 8 | 0 |
| 2 | 0.615 | 1.000 | 5 | 0 |
| 3 | 0.800 | 1.000 | 2 | 0 |
| 4 | 1.000 | 0.875 | 0 | 1 |
| 5 | 1.000 | 0.500 | 0 | 4 |

What worked: raising the cutoff. Threshold 3 is the highest line that still finds all 8 test knocks. False alarms fall from 11 to 2, and precision rises from 0.421 to 0.800. That is the cutoff saved with the weights. The notebook prefers a false knock to a missed one, so 3 is the operating point. Threshold 4 reaches precision 1.000 by missing 1 of the 8 knocks. Threshold 5 misses 4 and does not improve on what threshold 4 already did.

What did not work: treating the cutoff as a new loss weight. `pos_weight` only changes training. The cutoff is the comparison after `model(x)`, and the notebook's test loop still uses `output > 0`. The sweep is a separate cell. The chosen cutoff was written into the checkpoint, not back into that loop.

At threshold 3, 2 of every 10 alarms are false. Those 2 non-knocks score as high as a real knock, because the next step up drops them and also drops a knock. That overlap comes from about 32 real knock recordings, copies of those same recordings, and a loss that would rather false-alarm than miss. A higher threshold does not separate it. Precision past this point moves if the model is retrained with a smaller `pos_weight`, or with knock examples that are not shifted copies of the same 32 clips.

The threshold is also not inside the network. Saving `state_dict` stores weights only. The notebook writes the cutoff next to the weights, and the demo applies it as `score > threshold` after loading:

```python
torch.save({"model_state_dict": model.state_dict(), "threshold": 3}, "knock-knock.pth")
```

## Next steps

The cutoff of 3 is as far as this model goes on these 32 recordings. Precision past 0.800 needs a different training run, and two of the printed numbers are still not what they say.

- Retrain with a smaller `pos_weight`. The weight near 9.8 is why every test knock is found, and why two non-knocks still score with a real one. The cutoff cannot separate that overlap.
- Retrain with a noisier data so that the model is able to handle more complex real world sounds at the same time

