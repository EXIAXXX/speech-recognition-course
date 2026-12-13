from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm


class ResidualConv(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv1d(channels, channels, 3, padding=1),
                                 nn.ReLU(), nn.Conv1d(channels, channels, 1))

    def forward(self, value):
        return value + self.net(value)


class FigureTemporalResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, value):
        return value + F.relu(self.conv(value))


class FigurePointwiseResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv1d(channels, channels, 1),
                                 nn.ReLU(), nn.Conv1d(channels, channels, 1))

    def forward(self, value):
        return value + self.net(value)


class FigureContentNet(nn.Module):
    """Figure 1 blocks at full width; text-specified 256-D output projection.

    The final projection's position is not drawn explicitly in Figure 1.
    We place it after the four full-width pointwise residual blocks rather
    than silently interpreting those blocks as 256-wide temporal blocks.
    """
    def __init__(self, mel_channels, width, code_dim):
        super().__init__()
        self.input = nn.Conv1d(mel_channels, width, 3, padding=1)
        self.front = nn.Conv1d(width, width, 3, padding=1)
        self.downsample = nn.Conv1d(width, width, 4, stride=2, padding=1)
        self.temporal = nn.Sequential(*[FigureTemporalResidual(width) for _ in range(2)])
        self.pointwise = nn.Sequential(*[FigurePointwiseResidual(width) for _ in range(4)])
        self.projection = nn.Conv1d(width, code_dim, 1)

    def forward(self, mel):
        value = F.relu(self.input(mel))
        value = value + F.relu(self.front(value))
        value = F.relu(self.downsample(value))
        return self.projection(self.pointwise(self.temporal(value)))


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes: int, code_dim: int, beta: float, data_init: bool = False,
                 ema_decay: float | None = None):
        super().__init__()
        self.embedding = nn.Embedding(num_codes, code_dim)
        nn.init.uniform_(self.embedding.weight, -1 / num_codes, 1 / num_codes)
        self.beta = beta
        self.ema_decay = ema_decay
        self._pending = None
        if ema_decay is not None:
            if not 0 <= ema_decay < 1:
                raise ValueError("VQ EMA decay must be in [0,1)")
            self.embedding.requires_grad_(False)
            self.register_buffer("ema_count", torch.ones(num_codes))
            self.register_buffer("ema_sum", self.embedding.weight.detach().clone())
            self.register_buffer("ema_updates", torch.tensor(0, dtype=torch.long))
        if data_init:
            self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def initialize_from_data(self, encoded):
        if not hasattr(self, "initialized") or bool(self.initialized):
            return
        flat = encoded.transpose(1, 2).reshape(-1, encoded.size(1)).float()
        if not torch.isfinite(flat).all():
            raise ValueError("Cannot initialize VQ from non-finite features")
        count = self.embedding.num_embeddings
        # Repeat random permutations, not a single common near-zero vector.
        indices = torch.cat([torch.randperm(len(flat), device=flat.device)
                             for _ in range(math.ceil(count / len(flat)))])[:count]
        centers = flat[indices].clone()
        if len(flat) < count:
            centers += torch.randn_like(centers) * flat.std(unbiased=False).clamp_min(1e-4) * .01
        self.embedding.weight.copy_(centers)
        if self.ema_decay is not None:
            self.ema_count.fill_(1)
            self.ema_sum.copy_(centers)
        self.initialized.fill_(True)

    def begin_update(self, enabled=True):
        """Collect all microbatches, without changing checkpointed centroids."""
        self._pending = None
        if self.ema_decay is not None and enabled and self.training:
            self._pending = (torch.zeros_like(self.ema_count), torch.zeros_like(self.ema_sum))

    def discard_update(self):
        self._pending = None

    @torch.no_grad()
    def commit_update(self):
        """Call exactly once after a successful optimizer update, never on AMP retry."""
        if self._pending is None:
            return
        count, total = self._pending
        if not bool(count.sum()):
            self.discard_update()
            return
        self.ema_count.mul_(self.ema_decay).add_(count, alpha=1 - self.ema_decay)
        self.ema_sum.mul_(self.ema_decay).add_(total, alpha=1 - self.ema_decay)
        # Unused centroids keep their position. No synthetic usage or code resets.
        valid = self.ema_count > 1e-5
        self.embedding.weight[valid] = self.ema_sum[valid] / self.ema_count[valid, None]
        self.ema_updates.add_(1)
        self.discard_update()

    def forward(self, encoded, loss_weights=None):
        if hasattr(self, "initialized") and not bool(self.initialized):
            if loss_weights is not None:
                raise RuntimeError('Initialize masked VQ from real training frames before tile training')
            if not self.training:
                raise RuntimeError("VQ codebook is uninitialized; initialize during training first")
            self.initialize_from_data(encoded)
        flat = encoded.transpose(1, 2).contiguous().view(-1, encoded.size(1)).float()
        with torch.autocast(device_type=encoded.device.type, enabled=False):
            codes = self.embedding.weight.float()
            distances = flat.square().sum(1, keepdim=True) + codes.square().sum(1) - 2 * flat @ codes.T
            indices = distances.argmin(1)
            quantized = self.embedding(indices).view(encoded.size(0), encoded.size(2), -1).transpose(1, 2)
            if loss_weights is None:
                loss = self.beta * F.mse_loss(encoded.float(), quantized.detach().float())
                if self.ema_decay is None:
                    loss = loss + F.mse_loss(quantized.float(), encoded.detach().float())
                weights = torch.ones_like(indices, dtype=torch.float32)
            else:
                if loss_weights.shape != (encoded.size(0), encoded.size(2)):
                    raise ValueError('VQ weights must match [batch, code_frames]')
                weights = loss_weights.to(device=encoded.device, dtype=torch.float32).flatten()
                if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any() or not bool(weights.sum()):
                    raise ValueError('VQ weights must be finite in [0,1] with positive support')
                w = weights.view(encoded.size(0), 1, encoded.size(2))
                denominator = weights.sum() * encoded.size(1)
                loss = self.beta * ((encoded.float()-quantized.detach().float()).square()*w).sum()/denominator
                if self.ema_decay is None:
                    loss = loss + ((quantized.float()-encoded.detach().float()).square()*w).sum()/denominator
            counts = (torch.bincount(indices, minlength=self.embedding.num_embeddings).float() if loss_weights is None else
                      torch.zeros(self.embedding.num_embeddings,device=encoded.device).index_add_(0,indices,weights))
            if self.training and self._pending is not None:
                with torch.no_grad():
                    self._pending[0].add_(counts)
                    self._pending[1].index_add_(0, indices, flat.detach() if loss_weights is None else flat.detach()*weights[:, None])
            probabilities = counts / counts.sum()
            perplexity = torch.exp(-(probabilities * torch.log(probabilities + 1e-10)).sum())
        # Subtract identical FP32 tensors FIRST, then add the selected code.
        # The usual z + (e - z).detach() loses small code values when z is
        # large, especially in FP16. That also makes AMP training differ from
        # FP32 inference. This order preserves the exact forward code while
        # retaining identity gradients to the encoder, not the embedding.
        encoded_fp32 = encoded.float()
        straight_through = quantized.detach().float() + (encoded_fp32 - encoded_fp32.detach())
        return straight_through, loss, {
            "perplexity": perplexity.detach(), "active_codes": (counts > 0).sum().detach(),
            "indices": indices.view(encoded.size(0), encoded.size(2)).detach(),
            "encoder_rms": encoded_fp32.detach().square().mean().sqrt() if loss_weights is None else ((encoded_fp32.detach().transpose(1,2).reshape(-1,encoded.size(1)).square()*weights[:,None]).sum()/(weights.sum()*encoded.size(1))).sqrt(),
            "code_rms": quantized.detach().float().square().mean().sqrt() if loss_weights is None else ((quantized.detach().float().transpose(1,2).reshape(-1,encoded.size(1)).square()*weights[:,None]).sum()/(weights.sum()*encoded.size(1))).sqrt(),
        }


class ContentEncoder(nn.Module):
    def __init__(self, mel_channels: int, config: dict):
        super().__init__()
        width, dim = config["encoder_channels"], config["code_dim"]
        self.net = nn.Sequential(
            nn.Conv1d(mel_channels, width, 3, padding=1), nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv1d(width, width, 4, stride=2, padding=1),
            ResidualConv(width), ResidualConv(width),
            nn.Conv1d(width, dim, 1),
            *[ResidualConv(dim) for _ in range(4)],
        )
        layout = config.get("encoder_layout", "legacy_independent_v1")
        if layout == "paper_figure1_v2":
            self.net = FigureContentNet(mel_channels, width, dim)
        elif layout != "legacy_independent_v1":
            raise ValueError(f"Unknown encoder layout: {layout}")
        self.normalize = config.get("vq_input_norm", False)
        self.quantizer = VectorQuantizer(config["num_codes"], dim, config["commitment_beta"],
                                         config.get("vq_data_init", False), config.get("vq_ema_decay"))

    def encode(self, mel):
        encoded = self.net(mel)
        if self.normalize:
            # Per-frame channel normalization, without learned scale/shift.
            # Run FP32 to keep a bounded RMS even when the convolutions use AMP.
            encoded = F.layer_norm(encoded.float().transpose(1, 2), (encoded.size(1),)).transpose(1, 2)
        return encoded

    def forward(self, mel, loss_weights=None):
        return self.quantizer(self.encode(mel), loss_weights)


class HiFiResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: list[int]):
        super().__init__()
        self.first = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel * d - d) // 2))
            for d in dilations
        ])
        self.second = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel, padding=(kernel - 1) // 2))
            for _ in dilations
        ])

    def forward(self, value):
        for first, second in zip(self.first, self.second):
            residual = second(F.leaky_relu(first(F.leaky_relu(value, 0.1)), 0.1))
            value = value + residual
        return value


class ConditionalHiFiGAN(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        width = config["decoder_channels"]
        local_dim = config["code_dim"] + 2 * config["prosody_hidden"]
        self.pre = weight_norm(nn.Conv1d(local_dim, width, 7, padding=3))
        self.speaker = nn.Conv1d(config["speaker_dim"], width, 1)
        self.upsamples = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for rate, kernel in zip(config["upsample_rates"], config["upsample_kernels"]):
            new_width = width // 2
            self.upsamples.append(weight_norm(nn.ConvTranspose1d(width, new_width, kernel, rate,
                                                                 padding=(kernel - rate) // 2)))
            self.blocks.append(nn.ModuleList([
                HiFiResidualBlock(new_width, k, config["resblock_dilations"])
                for k in config["resblock_kernels"]
            ]))
            width = new_width
        self.post = weight_norm(nn.Conv1d(width, 1, 7, padding=3))

    def forward(self, local, speaker):
        value = self.pre(local) + self.speaker(speaker.unsqueeze(-1))
        for upsample, blocks in zip(self.upsamples, self.blocks):
            value = upsample(F.leaky_relu(value, 0.1))
            value = sum(block(value) for block in blocks) / len(blocks)
        return torch.tanh(self.post(F.leaky_relu(value, 0.1))).squeeze(1)


class Anonymizer(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        model = config["model"]
        self.content = ContentEncoder(config["audio"]["n_mels"], model)
        self.prosody = nn.GRU(2, model["prosody_hidden"], batch_first=True, bidirectional=True)
        self.decoder = ConditionalHiFiGAN(model)

    def forward(self, mel, prosody, speaker, code_weights=None):
        content, vq_loss, stats = self.content(mel, code_weights)
        content = F.interpolate(content, size=mel.size(-1), mode="nearest")
        rhythm, _ = self.prosody(prosody.transpose(1, 2))
        local = torch.cat((content, rhythm.transpose(1, 2)), dim=1)
        wave = self.decoder(local, speaker)
        return wave, vq_loss, stats


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, base: int):
        super().__init__()
        self.period = period
        widths = [1, base, base * 4, base * 8, base * 16, base * 16]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(widths[i], widths[i + 1], (5, 1),
                                 stride=(3 if i < 4 else 1, 1), padding=(2, 0)))
            for i in range(5)
        ])
        self.post = weight_norm(nn.Conv2d(widths[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wave):
        value = wave.unsqueeze(1)
        extra = (-value.size(-1)) % self.period
        if extra:
            if torch.are_deterministic_algorithms_enabled():
                # Equivalent right reflection. CUDA's reflection-pad backward
                # is nondeterministic; slicing/flip/cat preserves this padding
                # convention while supporting deterministic GAN updates.
                if extra >= value.size(-1):
                    raise ValueError('Reflection padding exceeds waveform length')
                value = torch.cat((value, value[..., -extra-1:-1].flip(-1)), dim=-1)
            else:
                value = F.pad(value, (0, extra), mode="reflect")
        value = value.reshape(value.size(0), 1, -1, self.period)
        features = []
        for conv in self.convs:
            value = F.leaky_relu(conv(value), 0.1)
            features.append(value)
        value = self.post(value)
        features.append(value)
        return value.flatten(1), features


class ScaleDiscriminator(nn.Module):
    def __init__(self, base: int):
        super().__init__()
        widths = [1, base * 4, base * 4, base * 8, base * 16, base * 32, base * 32, base * 32]
        kernels, strides, groups = [15, 41, 41, 41, 41, 41, 5], [1, 2, 2, 4, 4, 1, 1], [1, 4, 16, 16, 16, 16, 1]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(widths[i], widths[i + 1], kernels[i], strides[i],
                                 padding=(kernels[i] - 1) // 2,
                                 groups=math.gcd(groups[i], math.gcd(widths[i], widths[i + 1]))))
            for i in range(7)
        ])
        self.post = weight_norm(nn.Conv1d(widths[-1], 1, 3, padding=1))

    def forward(self, wave):
        value, features = wave.unsqueeze(1), []
        for conv in self.convs:
            value = F.leaky_relu(conv(value), 0.1)
            features.append(value)
        value = self.post(value)
        features.append(value)
        return value.flatten(1), features


class DiscriminatorBank(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        base = config["model"]["discriminator_channels"]
        self.periods = nn.ModuleList([PeriodDiscriminator(p, base) for p in (3, 5, 7)])
        self.scales = nn.ModuleList([ScaleDiscriminator(base) for _ in range(3)])

    def forward(self, wave):
        results = [model(wave) for model in self.periods]
        for i, model in enumerate(self.scales):
            if i:
                wave = F.avg_pool1d(wave.unsqueeze(1), 4, 2, padding=1).squeeze(1)
            results.append(model(wave))
        return results
