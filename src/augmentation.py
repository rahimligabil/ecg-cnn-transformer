"""Conservative, training-only augmentations in physical mV on CUDA batches."""
import torch


def electrode_noise(potentials):
    """Map 9 electrode perturbations (RA, LA, LL, chest1..6) into 12 leads."""
    ra, la, ll = potentials[:, 0], potentials[:, 1], potentials[:, 2]
    limb = torch.stack([la - ra, ll - ra, ll - la, ra - (la + ll) / 2,
                        la - (ra + ll) / 2, ll - (ra + la) / 2], dim=1)
    chest = potentials[:, 3:] - ((ra + la + ll) / 3).unsqueeze(1)
    return torch.cat([limb, chest], dim=1)


def augment_batch(x, preprocessing, config, training=True, generator=None):
    if not training or not config.get('enabled', False):
        return x  # evaluation never consumes random numbers or alters signals
    if x.ndim != 3 or x.shape[1] != 12 or not torch.isfinite(x).all():
        raise ValueError('Augmentation expects finite [B,12,T]')
    p = config.get('probability', .5)
    scaling = config.get('scale_range', [.95, 1.05])
    shift = config.get('max_shift_samples', 5)
    noise = config.get('electrode_noise_std_mv', .005)
    if not 0 <= p <= 1 or not 0 < scaling[0] <= scaling[1] or not 0 <= shift < x.shape[-1] or noise < 0:
        raise ValueError('Invalid augmentation ranges')
    b, _, length = x.shape
    rand = lambda shape: torch.rand(shape, device=x.device, generator=generator)
    stats = preprocessing['normalization']
    mean = torch.as_tensor(stats['mean'], device=x.device, dtype=x.dtype).view(1, 12, 1)
    std = torch.as_tensor(stats['std'], device=x.device, dtype=x.dtype).view(1, 12, 1)
    physical = x * std + mean
    scale = scaling[0] + (scaling[1] - scaling[0]) * rand((b, 1, 1))
    physical = physical * torch.where(rand((b, 1, 1)) < p, scale, 1.)
    if shift:
        offsets = torch.randint(-shift, shift + 1, (b, 1, 1), device=x.device, generator=generator)
        offsets = offsets * (rand((b, 1, 1)) < p)
        indices = (torch.arange(length, device=x.device).view(1, 1, -1) - offsets).clamp(0, length - 1)
        physical = physical.gather(2, indices.expand(b, 12, length))
    if noise:
        potentials = torch.randn((b, 9, length), device=x.device, dtype=x.dtype, generator=generator) * noise
        physical = physical + electrode_noise(potentials) * (rand((b, 1, 1)) < p)
    result = (physical - mean) / std
    if not torch.isfinite(result).all():
        raise ValueError('Non-finite augmented signal')
    return result
