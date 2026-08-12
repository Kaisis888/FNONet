import tempfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fnonet import FNONet, FNONetConfig, FNONetTrainer, TrainerConfig, make_windows


def small_model(**kwargs):
    n_outputs = kwargs.pop("n_outputs", 3)
    return FNONet(
        n_channels=4,
        n_outputs=n_outputs,
        sfreq=128,
        n_fft=32,
        stft_hop=8,
        width=8,
        spatial_layers=1,
        temporal_layers=1,
        spatial_modes_channel=2,
        temporal_modes=2,
        sequence_hidden=12,
        sequence_layers=1,
        topology_grid=(5, 5),
        topology_padding=1,
        spatial_modes_h=2,
        spatial_modes_w=2,
        dropout=0.0,
        topology_dropout=0.0,
        **kwargs,
    )


def test_channel_input_shapes():
    model = small_model(spatial_mode="channel")
    assert model(torch.randn(2, 4, 64)).shape == (2, 3)
    assert model(torch.randn(2, 3, 4, 64)).shape == (2, 3, 3)


def test_topology_input_shape():
    positions = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=np.float32)
    model = small_model(spatial_mode="topology", channel_positions=positions)
    assert model(torch.randn(2, 4, 64)).shape == (2, 3)


def test_save_load():
    model = small_model(spatial_mode="channel")
    model.eval()
    x = torch.randn(2, 4, 64)
    expected = model(x)
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        loaded = FNONet.from_pretrained(d)
        loaded.eval()
        torch.testing.assert_close(loaded(x), expected)


def test_windows():
    x = torch.randn(4, 100)
    assert make_windows(x, 40, 20).shape == (4, 4, 40)


@pytest.mark.parametrize(
    ("task", "n_outputs", "target_shape"),
    [
        ("multilabel", 3, (2, 3)),
        ("regression", 1, (2, 1)),
    ],
)
def test_supported_tasks(task, n_outputs, target_shape):
    model = small_model(task=task, n_outputs=n_outputs, spatial_mode="channel")
    output = model(torch.randn(2, 4, 64))
    assert output.shape == target_shape
    assert model.predict(torch.randn(2, 4, 64)).shape == target_shape


def test_no_sequence_model_and_variable_length():
    model = small_model(sequence_model="none", spatial_mode="channel")
    assert model(torch.randn(2, 4, 64)).shape == (2, 3)
    assert model(torch.randn(2, 3, 4, 80)).shape == (2, 3, 3)


def test_streaming_state():
    model = small_model(spatial_mode="channel")
    logits, hidden = model.forward_stream(torch.randn(2, 4, 64))
    assert logits.shape == (2, 3)
    assert hidden is not None
    next_logits, next_hidden = model.forward_stream(torch.randn(2, 4, 64), hidden)
    assert next_logits.shape == (2, 3)
    assert next_hidden[0].shape == hidden[0].shape


def test_one_epoch_training():
    model = small_model(spatial_mode="channel")
    x = torch.randn(4, 4, 64)
    y = torch.tensor([0, 1, 2, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    trainer = FNONetTrainer(model, TrainerConfig(epochs=1, amp=False), device="cpu")
    history = trainer.fit(loader, loader)
    metrics = trainer.evaluate(loader)
    assert len(history["train_loss"]) == 1
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_invalid_configuration_and_input():
    with pytest.raises(ValueError, match="task"):
        FNONetConfig(4, 3, 128, task="invalid").validate()
    model = small_model(spatial_mode="channel")
    with pytest.raises(ValueError, match="expected 4 channels"):
        model(torch.randn(2, 5, 64))
    with pytest.raises(ValueError, match="n_fft=32"):
        model(torch.randn(2, 4, 16))
