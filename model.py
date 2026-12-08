import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.Module):
    """Channel-wise Layer Normalization for 2D Spatial Feature Maps."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias

class DegradationEncoder(nn.Module):
    """Degradation descriptor (AD2 branch).

    cell=None : global average pooling -> one vector per image [B, D].
    cell=32   : average pooling over 32x32 input-pixel cells -> map [B, D, h, w].
                The cell size is fixed in pixels, so it means the same thing on
                training crops and on full-resolution images. No extra parameters.
    """
    def __init__(self, in_channels=3, embed_dim=64, num_classes=2, cell=None):
        super().__init__()
        self.cell = cell
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, embed_dim, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        feat = self.conv[:-1](x)
        pooled = self.conv[-1](feat).flatten(1)      # [B, D]
        logits = self.classifier(pooled)
        if self.cell is None:
            return pooled, logits
        k = self.cell // 2                            # features are at stride 2
        return F.avg_pool2d(feat, k, ceil_mode=True), logits

class FiLMConditioning(nn.Module):
    """Conditions features on the descriptor. All modes start as the identity.

    film    : x + a * (gamma*x + beta)      (the paper's gated FiLM)
    scale   : x + a * gamma*x
    shift   : x + a * beta
    ungated : x + gamma*x + beta            (zero-initialised projection, no gate)
    cln     : x + a * (gamma*LN(x) + beta)  (conditional layer normalisation)
    concat  : x + a * Conv1x1([x, token])
    A spatial token [B, D, h, w] gives position-dependent gamma/beta.
    """
    def __init__(self, token_dim=64, num_features=48, mode="film"):
        super().__init__()
        self.mode = mode
        if mode == "concat":
            self.mix = nn.Conv2d(num_features + token_dim, num_features, 1)
        elif mode == "ungated":
            self.mlp = nn.Sequential(nn.Linear(token_dim, num_features * 2))
            nn.init.zeros_(self.mlp[0].weight)
            nn.init.zeros_(self.mlp[0].bias)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(token_dim, num_features * 2),
                nn.LeakyReLU(0.2, inplace=True)
            )
        if mode == "cln":
            self.norm = LayerNorm2d(num_features)
        if mode != "ungated":
            self.gamma_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, token):
        if token.dim() == 2:
            token = token[:, :, None, None]           # [B, D, 1, 1]
        size = x.shape[-2:]
        if self.mode == "concat":
            t = token.expand(-1, -1, *size) if token.shape[-2:] == (1, 1) else self._up(token, size)
            return x + self.gamma_bias * self.mix(torch.cat([x, t], dim=1))
        params = self.mlp(token.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if params.shape[-2:] != (1, 1):
            params = self._up(params, size)
        gamma, beta = torch.chunk(params, 2, dim=1)
        if self.mode == "ungated":
            return x + x * gamma + beta
        if self.mode == "scale":
            mod = x * gamma
        elif self.mode == "shift":
            mod = beta.expand_as(x)
        elif self.mode == "cln":
            mod = self.norm(x) * gamma + beta
        else:
            mod = x * gamma + beta
        return x + self.gamma_bias * mod

    @staticmethod
    def _up(t, size):
        return F.interpolate(t, size=size, mode="bilinear", align_corners=False)

class MDTA(nn.Module):
    """Multi-DConv Head Transposed Self-Attention (Channel-wise Self Attention)."""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, c // self.num_heads, h * w)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = out.view(b, c, h, w)
        out = self.project_out(out)
        return out

class GDFN(nn.Module):
    """Gated-DConv Feed-Forward Network."""
    def __init__(self, dim, ffn_expansion_factor=2.66):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1, groups=hidden_features * 2, bias=False)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class RestormerBlock(nn.Module):
    """Core Restormer Transformer Block: LayerNorm -> MDTA -> LayerNorm -> GDFN."""
    def __init__(self, dim, num_heads=4, ffn_expansion_factor=2.66):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, ffn_expansion_factor)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class DualAttentionBottleneck(nn.Module):
    """Channel + Spatial Dual Attention Bottleneck Block."""
    def __init__(self, dim):
        super().__init__()
        # Channel Attention
        self.ca_pool = nn.AdaptiveAvgPool2d(1)
        self.ca_mlp = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        # Spatial Attention
        self.sa_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        ca_weight = self.ca_mlp(self.ca_pool(x))
        x_ca = x * ca_weight

        # Spatial attention
        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        sa_weight = self.sa_conv(torch.cat([avg_out, max_out], dim=1))
        out = x_ca * sa_weight
        return out

class AD2Restormer(nn.Module):
    """
    High-Performance Real-Time Vision Restormer Architecture.
    Includes Dynamic Degradation Token T_d, FiLM Conditioning, 3-Stage U-Net Restormer,
    Dual-Attention Bottleneck, and Global Residual Learning (I + R).
    """
    def __init__(self, in_channels=3, out_channels=3, dim=48, num_blocks=(2, 2, 2), num_heads=(1, 2, 4),
                 num_degradations=2, ffn_expansion_factor=2.66, conditioning="film"):
        """conditioning: none | film | scale | shift | ungated | cln | concat | spatial.
        'spatial' is gated FiLM driven by a per-region descriptor (same parameter count as film)."""
        super().__init__()
        self.conditioning = conditioning
        conditioned = conditioning != "none"
        mode = "film" if conditioning == "spatial" else conditioning

        # Dynamic Degradation Token Predictor
        self.deg_encoder = DegradationEncoder(
            in_channels, 64, num_degradations, cell=32 if conditioning == "spatial" else None
        ) if conditioned else None

        # Shallow Feature Extractor
        self.shallow_conv = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1)

        # Stage 1 Encoder
        self.film1 = FiLMConditioning(64, dim, mode) if conditioned else None
        self.enc1 = nn.Sequential(*[RestormerBlock(dim, num_heads[0], ffn_expansion_factor) for _ in range(num_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=4, stride=2, padding=1)

        # Stage 2 Encoder
        self.film2 = FiLMConditioning(64, dim * 2, mode) if conditioned else None
        self.enc2 = nn.Sequential(*[RestormerBlock(dim * 2, num_heads[1], ffn_expansion_factor) for _ in range(num_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=4, stride=2, padding=1)

        # Stage 3 Encoder
        self.film3 = FiLMConditioning(64, dim * 4, mode) if conditioned else None
        self.enc3 = nn.Sequential(*[RestormerBlock(dim * 4, num_heads[2], ffn_expansion_factor) for _ in range(num_blocks[2])])

        # Dual-Attention Bottleneck
        self.bottleneck = DualAttentionBottleneck(dim * 4)

        # Stage 3 Decoder
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(dim * 4, dim * 2, kernel_size=2, stride=2),
            LayerNorm2d(dim * 2)
        )
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1)
        self.dec2 = nn.Sequential(*[RestormerBlock(dim * 2, num_heads[1], ffn_expansion_factor) for _ in range(num_blocks[1])])

        # Stage 2 Decoder
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(dim * 2, dim, kernel_size=2, stride=2),
            LayerNorm2d(dim)
        )
        self.reduce1 = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.dec1 = nn.Sequential(*[RestormerBlock(dim, num_heads[0], ffn_expansion_factor) for _ in range(num_blocks[0])])

        # Residual Prediction Layer
        self.residual_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, out_channels, kernel_size=3, padding=1)
        )

        # Zero-initialize residual prediction output to start from identity map
        nn.init.zeros_(self.residual_conv[-1].weight)
        nn.init.zeros_(self.residual_conv[-1].bias)

    def _cond(self, film, x, token):
        return x if film is None else film(x, token)

    def forward(self, x, token_d=None):
        # 1. Degradation descriptor (may be supplied, e.g. shared across tiles)
        deg_logits = None
        if token_d is None and self.deg_encoder is not None:
            token_d, deg_logits = self.deg_encoder(x)

        # 2. Shallow Feature Extraction
        f0 = self.shallow_conv(x)

        # 3. Encoder Stage 1
        f1 = self._cond(self.film1, f0, token_d)
        f1 = self.enc1(f1)

        # 4. Downsample to Stage 2
        f2_in = self.down1(f1)
        f2 = self._cond(self.film2, f2_in, token_d)
        f2 = self.enc2(f2)

        # 5. Downsample to Stage 3
        f3_in = self.down2(f2)
        f3 = self._cond(self.film3, f3_in, token_d)
        f3 = self.enc3(f3)

        # 6. Bottleneck Block
        b_feat = self.bottleneck(f3)

        # 7. Decoder Stage 3 (Upsample + Skip Connection)
        d2 = self.up2(b_feat)
        d2 = self.reduce2(torch.cat([d2, f2], dim=1))
        d2 = self.dec2(d2)

        # 8. Decoder Stage 2 (Upsample + Skip Connection)
        d1 = self.up1(d2)
        d1 = self.reduce1(torch.cat([d1, f1], dim=1))
        d1 = self.dec1(d1)

        # 9. Global Residual Prediction
        predicted_residual = self.residual_conv(d1)

        # 10. Global Residual Addition
        clean_out = x + predicted_residual

        return clean_out, deg_logits, token_d


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def build_model(variant="film", num_degradations=3, dim=48, num_blocks=(2, 2, 2), ffn=2.66):
    """Build a named study variant and return (model, config).

    'none_wide' is the unconditioned model with the GDFN widened until its parameter
    count is as close as possible to the conditioned model's.
    """
    cfg = dict(dim=dim, num_blocks=tuple(num_blocks), num_degradations=num_degradations,
               ffn_expansion_factor=ffn, conditioning=variant)
    if variant == "film_noaux":            # same network as film; trainer drops the CE loss
        cfg["conditioning"] = "film"
    if variant == "none_wide":
        goal = count_params(AD2Restormer(**{**cfg, "conditioning": "film"}))
        cfg["conditioning"] = "none"
        cfg["ffn_expansion_factor"] = min(
            (ffn + i / (4 * dim) for i in range(0, 2 * dim)),
            key=lambda e: abs(count_params(AD2Restormer(**{**cfg, "ffn_expansion_factor": e})) - goal))
    return AD2Restormer(**cfg), cfg


def load_model(path, device="cpu"):
    """Strictly load a legacy raw state_dict or a new training checkpoint (EMA weights)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "ema" in ckpt:
        model = AD2Restormer(**ckpt["config"])
        state = ckpt["ema"]
    else:
        state = ckpt
        model = AD2Restormer(num_degradations=state["deg_encoder.classifier.2.weight"].shape[0])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
