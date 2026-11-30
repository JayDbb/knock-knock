# Knock Knock

A small CNN that decides whether a short clip is a knock on a wooden door. Everything else in [ESC-50](https://github.com/karolpiczak/ESC-50) — dogs, vacuums, thunder, creaks, rain — is the negative class.

The intended use is someone working in noise-cancelling headphones. Missing the knock matters more than a false alarm, so the model is trained to prefer recall, and a cutoff chosen after training is what makes the detector usable. On the held-out ESC-50 clips, a logit above 3 catches all 8 test knocks and raises 2 false alarms out of 392 other sounds.

Training and the write-up of what failed live in `knock-knock.ipynb` and `post-mortem.md`. This page is how the pieces fit together.

## From a clip to a yes or no

The network never sees the waveform. A log-mel spectrogram is painted with the viridis colormap, read back as an RGB image, and resized to the shape the first convolution expects. The CNN returns one logit. There is no sigmoid in the network. The cutoff is a comparison applied afterward, and it is stored next to the weights in `knock-knock.pth`.

```mermaid
flowchart LR
  wav["Waveform<br/>5 seconds, 44.1 kHz"]
  mel["Log-mel spectrogram<br/>64 mels, hop 160<br/>f_min 50 Hz, top 80 dB"]
  png["Viridis PNG, read as RGB<br/>resized to 3 x 64 x 862"]
  cnn["CNN<br/>one logit"]
  cut{"Logit above 3?"}
  yes["Knock"]
  no["Not a knock"]

  wav --> mel --> png --> cnn --> cut
  cut -->|yes| yes
  cut -->|no| no
```

A mel scale spends more bins on the band where a knock's attack sits. The log scale keeps that short hit from disappearing into the quiet rest of the clip. Frequencies below 50 Hz are dropped so room rumble is not part of the picture.

## The network

Four convolution blocks, then a global pool and a single score. Each block is a 3×3 convolution with padding 1, so the spatial size stays put until max-pooling halves it. The spectrogram is only 64 pixels tall, and three pools are as many as that height allows: another one would leave the next convolution with nothing to read.

```mermaid
flowchart TB
  input["Input<br/>3 x 64 x 862"]

  b1["Block 1<br/>Conv 3 to 32, 3x3, pad 1<br/>BatchNorm, ReLU<br/>MaxPool 2x2<br/>32 x 32 x 431"]
  b2["Block 2<br/>Conv 32 to 64, 3x3, pad 1<br/>BatchNorm, ReLU<br/>MaxPool 2x2<br/>64 x 16 x 215"]
  b3["Block 3<br/>Conv 64 to 128, 3x3, pad 1<br/>BatchNorm, ReLU<br/>MaxPool 2x2<br/>128 x 8 x 107"]
  b4["Block 4<br/>Conv 128 to 256, 3x3, pad 1<br/>BatchNorm, ReLU<br/>256 x 8 x 107"]

  head["Head<br/>AdaptiveAvgPool to 1x1<br/>Flatten to 256<br/>Linear 256 to 1"]
  logit["One logit"]

  input --> b1 --> b2 --> b3 --> b4 --> head --> logit
```

The 256 in the last convolution is the number of learned filters, not a color channel and not the 0–255 range of the PNG. Global average pooling collapses the leftover 8×107 map to one number per filter. `Linear(256, 1)` turns those 256 numbers into the logit that `BCEWithLogitsLoss` trains against.

The three RGB channels are the viridis colormap of a single loudness value. The first layer is sized for three channels because that is the file that gets saved.

## Training

ESC-50 has 2,000 clips, 40 per category. The label is `door_wood_knock` against the other 49 categories: 40 knocks, 1,960 other clips. A stratified 80/20 split (`random_state=42`) puts 32 knocks in training and 8 in test. The test clips are never augmented.

Those 32 knocks are copied four ways, by rolling the hit 0.5 or 1.0 seconds and shifting pitch by 1 or 2 semitones. Training then has 160 knock images and 1,568 others. Time stretch was not used. A knock is a short hit, and stretching it turns the hit into a scrape.

| | Setting |
| --- | --- |
| Loss | `BCEWithLogitsLoss`, positive weight 1568 / 160 ≈ 9.8 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.01 |
| Batch size | 16 (108 updates per epoch) |
| Epochs | 50 |
| Decision | Logit compared with 3 |

The weight is why a miss costs more than a false alarm. The cutoff is chosen after training and does not change the weights. At logit > 3 on the test set: precision 0.800, recall 1.000, F1 0.889, 2 false knocks, 0 missed. That cutoff was picked on the same 400 clips used to report the score, and the split is random rather than ESC-50's official folds, so treat 0.800 as a slightly optimistic reading. The longer account is in `post-mortem.md`.

## Try a recording

The page in `frontend/` loads `knock-knock.pth` and runs the same spectrogram path as the notebook. Audio stays on the machine. From the environment that can already import torch:

```bash
cd frontend
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Allow the microphone, tap once to listen, and tap again to score the clip. The button stays off until the checkpoint loads. A knock played on its own is what the network was trained to hear. A knock that is quieter than the rest of the clip often scores under the cutoff.

`frontend/requirements.txt` is FastAPI, uvicorn, python-multipart, and soundfile. Torch, torchaudio, Pillow, and matplotlib come from the notebook environment. TorchCodec needs a real FFmpeg install (conda-forge FFmpeg 8 worked here). The PyPI `ffmpeg` package does not provide the libraries TorchCodec loads.

## Layout

| Path | What it is |
| --- | --- |
| `knock-knock.ipynb` | Data prep, training, the threshold sweep, and the save |
| `knock-knock.pth` | Weights and the cutoff of 3 |
| `esc50.csv` | ESC-50 metadata |
| `audio/` | The 2,000 wav files named in that CSV |
| `spectrograms/` | Log-mel PNGs, including the augmented training knocks |
| `frontend/` | Local microphone page |
| `individual-project-report.md` | The project report |
| `post-mortem.md` | What was tried, what broke, and what the numbers mean |

## Data

ESC-50 is Karol Piczak's Environmental Sound Classification dataset (2015), available from [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) under a Creative Commons Attribution-NonCommercial license. The clips come from Freesound and are not cleared for a commercial product.

Piczak, K. J. (2015). ESC: Dataset for environmental sound classification. In *Proceedings of the 23rd ACM International Conference on Multimedia* (pp. 1015–1018). https://doi.org/10.1145/2733373.2806390
# knock-knock
