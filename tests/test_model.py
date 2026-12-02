import pytest
import torch
from src.model import AttentionPooling, ECGCNNTransformer, PositionalEncoding, ResidualStage
from src.utils import load_checkpoint, save_checkpoint


def test_default_architecture_shapes_and_backward():
    model = ECGCNNTransformer()
    shapes = []
    hooks = [stage.register_forward_hook(lambda _, args, output: shapes.append(tuple(output.shape)))
             for stage in model.encoder]
    x = torch.randn(3, 12, 1000)
    logits, attention = model(x, return_attention=True)
    assert shapes == [(3, 32, 500), (3, 64, 250), (3, 128, 125)]
    assert logits.shape == (3, 5)
    assert attention.shape == (3, 125)
    torch.testing.assert_close(attention.sum(1), torch.ones(3))
    loss = torch.nn.BCEWithLogitsLoss()(logits, torch.randint(2, (3, 5)).float())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.pool.score.weight.grad.abs().sum() > 0
    assert len(model.transformer.layers) == 3
    assert all(layer.self_attn.num_heads == 4 for layer in model.transformer.layers)
    assert sum(p.numel() for p in model.parameters()) < 1_000_000
    for hook in hooks:
        hook.remove()


@pytest.mark.parametrize('input_channels,output_channels,stride,length', [(12, 32, 2, 1000), (32, 32, 1, 125), (32, 32, 2, 127)])
def test_residual_projection_alignment(input_channels, output_channels, stride, length):
    stage = ResidualStage(input_channels, output_channels, stride=stride)
    x = torch.randn(2, input_channels, length)
    assert stage.main(x).shape == stage.shortcut(x).shape
    assert stage(x).shape == (2, output_channels, (length + stride - 1) // stride)


@pytest.mark.parametrize('d_model', [64, 127, 128])
def test_positional_encoding(d_model):
    position = PositionalEncoding(d_model, 20)
    x = position(torch.zeros(2, 10, d_model))
    assert x.shape == (2, 10, d_model)
    assert not torch.equal(x[0, 0], x[0, 1])
    assert not list(position.parameters())
    with pytest.raises(ValueError):
        position(torch.zeros(1, 21, d_model))


def test_attention_pool_is_learnable_and_not_forced_average():
    pool = AttentionPooling(2)
    with torch.no_grad():
        pool.score.weight.copy_(torch.tensor([[2., 0.]]))
        pool.score.bias.zero_()
    x = torch.tensor([[[0., 0.], [2., 1.]]], requires_grad=True)
    result, weights = pool(x, return_weights=True)
    assert weights[0, 1] > weights[0, 0]
    assert not torch.allclose(result, x.mean(1))
    result.sum().backward()
    assert pool.score.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('kwargs', [{'kernel_size': 6}, {'d_model': 127}, {'channels': [32, 64]}, {'num_classes': 4}, {'num_layers': 0}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ECGCNNTransformer(**kwargs)


def test_configurable_projection_and_odd_lengths():
    model = ECGCNNTransformer(channels=[16, 32, 64], d_model=96, nhead=4, dim_feedforward=192).eval()
    assert isinstance(model.projection, torch.nn.Linear)
    assert model(torch.randn(2, 12, 999)).shape == (2, 5)


def test_checkpoint_and_inference_consistency(tmp_path):
    model = ECGCNNTransformer().eval()
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        expected = model(x)
    path = tmp_path / 'model.pt'
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': 2})
    restored = ECGCNNTransformer().eval()
    payload = load_checkpoint(path)
    restored.load_state_dict(payload['model'])
    with torch.no_grad():
        torch.testing.assert_close(expected, restored(x), rtol=0, atol=0)
    assert payload['epoch'] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_mixed_precision_forward_backward_and_eval():
    model = ECGCNNTransformer().cuda()
    x = torch.randn(4, 12, 1000, device='cuda')
    with torch.autocast('cuda'):
        logits = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda'):
        assert torch.isfinite(model(x)).all()
