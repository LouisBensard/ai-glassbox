"""Stage 4 gate (part 1). Step 13 and 14: network shapes, the zero-initialised output, slips, EMA."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M


def test_mlp_shapes_and_zero_start():
    net = M.MLPDenoiser(4, hidden=32, num_classes=2)
    x = torch.randn(5, 4)
    out = net(x, torch.arange(5).float(), torch.tensor([0, 1, -1, 0, 1]))
    assert out.shape == (5, 4)
    assert out.abs().max().item() == 0.0  # untrained apprentice outputs exactly zero


def test_unet_shapes_and_slip_changes_output():
    net = M.TinyUNet(ch=16, num_classes=10, dropout=0.0)
    torch.nn.init.normal_(net.conv_out.weight, std=0.1)  # undo the zero start to see conditioning
    x = torch.randn(3, 1, 28, 28)
    t = torch.tensor([1.0, 500.0, 1000.0])
    out_a = net(x, t, torch.tensor([3, 3, 3]))
    out_b = net(x, t, torch.tensor([7, 7, 7]))
    out_null = net(x, t, None)
    assert out_a.shape == x.shape
    assert not torch.allclose(out_a, out_b) and not torch.allclose(out_a, out_null)


def test_ema_rate_and_halflife():
    net = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(net.weight)
    ema = M.EMA(net, decay=0.9, warmup=False)
    torch.nn.init.ones_(net.weight)
    for _ in range(10):
        ema.update(net)
    assert ema.model.weight.item() == approx(1 - 0.9 ** 10)
    assert torch.log(torch.tensor(2.0)).item() / (1 - 0.9999) == approx(6931, abs=1)


def test_label_dropout_rate():
    y = torch.zeros(100_000, dtype=torch.long)
    out = M.drop_labels(y, 0.1, torch.Generator().manual_seed(0))
    assert (out == M.NULL_LABEL).float().mean().item() == approx(0.1, abs=0.005)
