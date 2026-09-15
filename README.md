# EEG_FNONet

**EEG_FNONet** is a dataset-agnostic Fourier Neural Operator network for EEG decoding. It converts raw EEG windows into spectral features, models spatial structure with Fourier operators, models within-window dynamics with temporal Fourier operators, and can optionally model sequences of EEG windows with a causal LSTM.

The package is designed so that dataset-specific loading, labels, subjects, event definitions, and evaluation protocols stay outside the model.

## Architecture

```text
Raw EEG
  -> optional common-average reference
  -> causal STFT
  -> log-spectrum + optional centered/delta features + optional slow signed features
  -> spatial encoder
       topology mode: electrode interpolation -> 2-D FNO -> spatial moments
       channel mode: 1-D channel FNO -> channel descriptors
  -> temporal 1-D FNO
  -> mean/slope/last/std temporal descriptors
  -> window embedding
  -> optional causal LSTM across windows
  -> task head
```

`topology` mode is closest to the original model. It uses actual electrode positions and a scalp grid. `channel` mode needs no electrode metadata and therefore works with arbitrary channel sets, but channel order becomes part of the model definition.

## Supported tasks

- multiclass classification
- multilabel classification
- regression
- independent EEG windows
- sequences of EEG windows
- arbitrary channel counts
- variable window lengths, as long as the input has at least `n_fft` samples
- arbitrary sampling rates
- optional 2-D or 3-D electrode coordinates
- optional MNE standard montages

## Installation

```bash
pip install -e .
```

With MNE montage support:

```bash
pip install -e ".[mne]"
```

## Input format

FNONet accepts PyTorch tensors in either form:

```text
[B, C, T]       batch, channels, samples
[B, S, C, T]    batch, sequence, channels, samples
```

For classification, labels are normally:

```text
[B]       for [B, C, T]
[B, S]    for [B, S, C, T]
```

The model does not require one fixed EEG amplitude unit. For cross-dataset work, normalize using statistics fitted **only on the training split**.

## Minimal example

```python
import torch
from fnonet import FNONet

x = torch.randn(16, 22, 500)

model = FNONet(
    n_channels=22,
    n_outputs=4,
    sfreq=250,
    spatial_mode="auto",
)

logits = model(x)
print(logits.shape)  # [16, 4]
```

If no positions are supplied, `spatial_mode="auto"` selects the channel-based spatial encoder.

## Topology-aware mode

```python
import torch
from fnonet import FNONet, positions_from_mne

channels = ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2"]
positions = positions_from_mne(channels, montage="standard_1020")

model = FNONet(
    n_channels=len(channels),
    n_outputs=2,
    sfreq=250,
    channel_names=channels,
    channel_positions=positions,
    spatial_mode="topology",
)

x = torch.randn(8, len(channels), 500)
logits = model(x)
```

You can also pass your own coordinate array with shape `[C, 2]` or `[C, 3]`. Three-dimensional coordinates are projected using their x-y plane.

## Sequence decoding

```python
sequence_model = FNONet(
    n_channels=22,
    n_outputs=2,
    sfreq=250,
)

x = torch.randn(4, 32, 22, 500)
logits = sequence_model(x)
print(logits.shape)  # [4, 32, 2]
```

The default sequence model is a causal LSTM. Disable it with:

```python
model = FNONet(
    n_channels=22,
    n_outputs=4,
    sfreq=250,
    sequence_model="none",
)
```

## Preprocessing utilities

```python
from fnonet import EEGStandardScaler, make_windows, align_channels

scaler = EEGStandardScaler(per_channel=True)
train_x = scaler.fit_transform(train_x)
test_x = scaler.transform(test_x)

windows = make_windows(signal, window_size=500, stride=50)

x_aligned = align_channels(
    x,
    source_names=["C3", "Cz", "C4"],
    target_names=["Fz", "C3", "Cz", "C4", "Pz"],
)
```

`align_channels` can be useful when a deployment dataset has a subset or reordered version of a training montage. Missing target channels are zero-filled by default.

## Training

```python
from torch.utils.data import DataLoader
from fnonet import EEGDataset, FNONetTrainer, TrainerConfig

train_loader = DataLoader(EEGDataset(train_x, train_y), batch_size=32, shuffle=True)
val_loader = DataLoader(EEGDataset(val_x, val_y), batch_size=64)

trainer = FNONetTrainer(
    model,
    TrainerConfig(epochs=100, lr=3e-4, patience=12),
)

history = trainer.fit(train_loader, val_loader)
metrics = trainer.evaluate(val_loader)
```

The trainer is intentionally small. Custom research pipelines can use `FNONet` as a normal `torch.nn.Module` and ignore the trainer entirely.

## Configuration

Important arguments:

| Argument | Meaning | Default |
|---|---|---:|
| `n_channels` | EEG channel count | required |
| `n_outputs` | classes, labels, or regression outputs | required |
| `sfreq` | sampling rate in Hz | required |
| `task` | `classification`, `multilabel`, `regression` | `classification` |
| `spatial_mode` | `auto`, `topology`, `channel` | `auto` |
| `n_fft` | STFT FFT size | 128 |
| `stft_hop` | STFT hop in samples | 16 |
| `fmin` | lowest retained frequency | 1 Hz |
| `fmax` | highest retained frequency | 55 Hz, clipped to Nyquist |
| `line_freq` | optional line-noise frequency | `None` |
| `spectral_features` | spectral feature family | `raw_delta` |
| `slow_features` | signed slow mean/delta/slope features | `True` |
| `car` | common-average reference inside the model | `True` |
| `width` | latent width | 64 |
| `spatial_layers` | spatial FNO blocks | 3 |
| `temporal_layers` | temporal FNO blocks | 3 |
| `sequence_model` | `lstm` or `none` | `lstm` |
| `sequence_hidden` | LSTM hidden size | 128 |

All parameters are stored in `model.config`.

## Spectral feature modes

- `raw`: log STFT amplitude
- `raw_delta`: raw + change relative to the first baseline frames
- `raw_centered`: raw + frequency-centered spectrum
- `raw_centered_delta`: raw + centered + baseline-relative change

If `line_freq` is set, the corresponding frequency bins can be excluded from the spectral input. Harmonics are excluded by default when they fall below Nyquist.

## Save and load

```python
model.save_pretrained("checkpoint")
restored = FNONet.from_pretrained("checkpoint")
```

This saves the model configuration, channel names, channel positions, and PyTorch state dictionary.

## Model introspection

```python
print(model.describe())
```

The returned dictionary contains the input convention, active spatial mode, task, parameter count, and complete configuration.

## What was removed from the research pipeline

The reusable model does **not** contain:

- WAY-EEG-GAL file paths or event columns
- fixed state names
- LOSO or participant splitting
- participant-specific caches
- memmap dataset construction
- early-event padding rules
- progress and boundary targets
- dataset-specific class weighting
- checkpoint sweeps across every epoch
- experiment aggregation and CSV reporting

Those belong to an experiment pipeline, not to FNONet itself.

## Benchmarking

FNONet does not bundle a dataset-specific benchmark because preprocessing, subject splits, label definitions, and evaluation protocols can change the result substantially. When reporting results, include the dataset, task, channel set, sampling rate, split protocol, number of subjects, random seeds, and metric. Fit every normalization step only on the training split.

## Citation

If FNONet supports your research, cite the software metadata in [`CITATION.cff`](CITATION.cff). Add a paper citation here if a peer-reviewed FNONet publication becomes available.

## Repository layout

```text
FNONet/
├── src/fnonet/
│   ├── config.py
│   ├── data.py
│   ├── layers.py
│   ├── model.py
│   ├── topology.py
│   └── training.py
├── examples/
├── tests/
├── .github/workflows/tests.yml
├── pyproject.toml
└── LICENSE
```

## Notes for cross-dataset use

1. Fit amplitude normalization only on the training data.
2. Keep channel ordering consistent in `channel` mode.
3. Prefer `topology` mode when reliable electrode coordinates are available.
4. Set `sfreq`, `n_fft`, `stft_hop`, and the frequency range for the dataset rather than blindly copying another experiment.
5. Use subject-independent validation when the intended deployment target is an unseen person.

## License

FNONet is licensed under the **PolyForm Noncommercial License 1.0.0**.

Noncommercial use, including qualifying research and educational use, is permitted subject to the full license terms in [`LICENSE`](LICENSE). Commercial use is not licensed under these terms and requires a separate agreement from the copyright holder.

See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md) for commercial licensing information.

## Streaming inference

For real-time decoding, pass the causal LSTM state from one window to the next:

```python
hidden = None
for window in stream:
    logits, hidden = model.forward_stream(window, hidden)
```

The model stores no hidden state internally, so different streams can be handled independently.
