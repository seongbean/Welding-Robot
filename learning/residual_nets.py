"""잔차 모델 신경망 (torch). learning/train_residual.py가 학습하고 learning/residual_policy.py가 실행한다.

docs/residual-imitation.md "후보 A·B"와 "평가 계획"의 모델 넷을 같은 입력·정답으로 둔다.
- 입력 x: 한 모델 주기(10 Hz)의 [관측 57개(section, profile, progress, mode; 토치 자세 뺌) + base_c 4개] = 61개,
  학습 세트 평균·표준편차로 정규화. Diffusion만 직전 주기까지 2프레임 (B, 2, 61), 나머지는 (B, 1, 61).
- 정답 y: 앞으로 H 주기의 잔차 4축 (좌우, 높이, 작업각, 진행각)을 축별 한도(±5 mm, ±10°)로 나눠 [-1, 1].
  mask (B, H)가 거짓인 칸은 손실에서 뺀다 (에피소드 끝 너머, 클러치 직전 제외 구간).
- 게이트 g: 그 주기 정답이 0이 아님 (경로 오차 보정 모델 위에 보정이 걸려 있음), 이진 분류.

모델 (MODELS)
- mlp: 프레임 하나 → 1스텝 (지금 설계의 MLP 잔차, R1).
- chunk_mlp: 같은 MLP가 H스텝 묶음 (R2, 묶음 출력만의 효과).
- act: 단면 9점 토큰 + 전역 토큰 트랜스포머 CVAE, H스텝 묶음 (R3). 추론 때 잠재 변수 0. 폭 기본 64
  (설계 제안 128은 CPU 학습에서 단계당 0.3초라 줄임, train_residual --width로 바꿈).
- diffusion: 1D 합성곱 조건 인코더 + 시간 1D U-Net(FiLM) 노이즈 제거, DDPM 학습·DDIM 추론, H스텝 (R4).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODELS = ('mlp', 'chunk_mlp', 'act', 'diffusion')
DEFAULT_H = {'mlp': 1, 'chunk_mlp': 10, 'act': 10, 'diffusion': 16}
DEFAULT_OBS_STEPS = {'mlp': 1, 'chunk_mlp': 1, 'act': 1, 'diffusion': 2}
N_PTS = 9
D_IN = 61       # 관측 57 + base_c 4
# 입력 61개 안의 단면 점 k 채널: 좌우, 높이, 틈새, 유효, 작업각, 진행각 (learning.features.make_obs 순서에서 토치 4개를 뺀 것)
PT_IDX = np.array([[3 * k, 3 * k + 1, 3 * k + 2, 27 + k, 36 + 2 * k, 37 + 2 * k] for k in range(N_PTS)])
GLOB_IDX = np.arange(54, 61)     # 진행도 s, 모드 2, base_c 4


def split_tokens(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (B, 61) → 점 채널 (B, 9, 6), 전역 (B, 7)."""
    return x[:, torch.as_tensor(PT_IDX, device=x.device)], x[:, torch.as_tensor(GLOB_IDX, device=x.device)]


def masked_mean(err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """err (B, H, 4), mask (B, H) → 칸 평균."""
    m = mask.float().unsqueeze(-1).expand_as(err)
    return (err * m).sum() / m.sum().clamp(min=1.0)


class ResidualNet(nn.Module):
    """공통 인터페이스. loss(x, y, mask, g, w) → (합 손실, 항목 dict), predict(x, ...) → (묶음 (B, K, H, 4) [-1,1], 게이트 로짓 (B,))."""

    kind = ''

    def gate_loss(self, logit: torch.Tensor, g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (F.binary_cross_entropy_with_logits(logit, g.float(), reduction='none') * w).sum() / w.sum().clamp(min=1e-6)


class MLPRes(ResidualNet):
    """프레임 하나 → H스텝 × 4 (tanh) + 게이트. H = 1이면 MLP 잔차(R1), 10이면 묶음 MLP(R2)."""

    kind = 'mlp'

    def __init__(self, H: int = 1, hidden: int = 256, layers: int = 2, n_obs: int = 1):
        super().__init__()
        self.H = H
        mods, d = [], D_IN * n_obs
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.trunk = nn.Sequential(*mods)
        self.head = nn.Linear(d, H * 4)
        self.gate = nn.Linear(d, 1)

    def _fwd(self, x):
        h = self.trunk(x.flatten(1))
        return torch.tanh(self.head(h)).view(-1, self.H, 4), self.gate(h).squeeze(-1)

    def loss(self, x, y, mask, g, w):
        pred, logit = self._fwd(x)
        l1 = masked_mean((pred - y).abs() * w[:, None, None], mask) / w.mean().clamp(min=1e-6)
        lg = self.gate_loss(logit, g, w)
        return l1 + 0.1 * lg, {'l1': float(l1.detach()), 'gate': float(lg.detach())}

    @torch.no_grad()
    def predict(self, x, **kw):
        pred, logit = self._fwd(x)
        return pred[:, None], logit


class ACTRes(ResidualNet):
    """ACT 잔차: 단면 9점 토큰 + 전역 토큰(진행도·모드·base_c) + 잠재 토큰 → 트랜스포머 인코더,
    H개 질의 디코더 → H스텝 × 4 (tanh). 학습 때 CVAE 인코더가 정답 묶음에서 잠재 변수를 뽑고, 추론 때는 0."""

    kind = 'act'

    def __init__(self, H: int = 10, d: int = 64, heads: int = 4, enc_layers: int = 3, dec_layers: int = 3,
                 latent: int = 16, ff: int | None = None, dropout: float = 0.1, kl_weight: float = 10.0):
        super().__init__()
        self.H, self.latent, self.kl_weight = H, latent, kl_weight
        ff = ff or 4 * d
        self.pt_in = nn.Linear(6, d)
        self.glob_in = nn.Linear(len(GLOB_IDX), d)
        self.z_in = nn.Linear(latent, d)
        self.pos = nn.Parameter(torch.randn(N_PTS + 2, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        dlayer = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dlayer, dec_layers)
        self.query = nn.Parameter(torch.randn(H, d) * 0.02)
        self.out = nn.Linear(d, 4)
        self.gate = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        # CVAE 인코더 (학습 때만): [cls, 전역, 정답 H스텝]
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.act_in = nn.Linear(4, d)
        self.vpos = nn.Parameter(torch.randn(H + 2, d) * 0.02)
        vlayer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.venc = nn.TransformerEncoder(vlayer, 2, enable_nested_tensor=False)
        self.vout = nn.Linear(d, 2 * latent)

    def _memory(self, x, z):
        pts, glob = split_tokens(x[:, -1])
        tok = torch.cat([self.z_in(z)[:, None], self.glob_in(glob)[:, None], self.pt_in(pts)], 1) + self.pos
        return self.enc(tok)

    def _decode(self, mem):
        q = self.query.expand(mem.shape[0], -1, -1)
        y = torch.tanh(self.out(self.dec(q, mem)))
        return y, self.gate(mem.mean(1)).squeeze(-1)

    def loss(self, x, y, mask, g, w):
        _, glob = split_tokens(x[:, -1])
        B = x.shape[0]
        tok = torch.cat([self.cls.expand(B, -1)[:, None], self.glob_in(glob)[:, None], self.act_in(y)], 1) + self.vpos
        stats = self.vout(self.venc(tok)[:, 0])
        mu, logvar = stats[:, :self.latent], stats[:, self.latent:].clamp(-10, 10)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        pred, logit = self._decode(self._memory(x, z))
        l1 = masked_mean((pred - y).abs() * w[:, None, None], mask) / w.mean().clamp(min=1e-6)
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum(-1).mean()
        lg = self.gate_loss(logit, g, w)
        return l1 + self.kl_weight * kl + 0.1 * lg, {'l1': float(l1.detach()), 'kl': float(kl.detach()), 'gate': float(lg.detach())}

    @torch.no_grad()
    def predict(self, x, **kw):
        z = torch.zeros(x.shape[0], self.latent, device=x.device)
        pred, logit = self._decode(self._memory(x, z))
        return pred[:, None], logit


# ---------------------------------------------------------------- Diffusion

def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


def cosine_betas(n: int, s: float = 0.008) -> torch.Tensor:
    """squaredcos_cap_v2 (Diffusion Policy 기본)."""
    t = torch.linspace(0, n, n + 1, dtype=torch.float64) / n
    ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return torch.clamp(1 - ab[1:] / ab[:-1], max=0.999).float()


class CondEncoder(nn.Module):
    """한 프레임 → 조건 벡터: 단면 9점 × 6채널을 거리 축 1D 합성곱(32 → 64)으로, 전역(진행도·모드·base_c)과 MLP로 합침."""

    def __init__(self, out: int = 128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(6, 32, 3, padding=1), nn.Mish(), nn.Conv1d(32, 64, 3, padding=1), nn.Mish())
        self.mlp = nn.Sequential(nn.Linear(64 * N_PTS + len(GLOB_IDX), 256), nn.Mish(), nn.Linear(256, out))

    def forward(self, x):                      # x (B, 61)
        pts, glob = split_tokens(x)
        h = self.conv(pts.transpose(1, 2)).flatten(1)
        return self.mlp(torch.cat([h, glob], -1))


class ResBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, cond: int, groups: int = 8):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv1d(cin, cout, 3, padding=1), nn.GroupNorm(groups, cout), nn.Mish())
        self.c2 = nn.Sequential(nn.Conv1d(cout, cout, 3, padding=1), nn.GroupNorm(groups, cout), nn.Mish())
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(x)
        scale, bias = self.film(c).unsqueeze(-1).chunk(2, 1)
        h = self.c2(h * (1 + scale) + bias)
        return h + self.skip(x)


class TemporalUNet(nn.Module):
    """(B, 4, H) 묶음 노이즈 예측. 두 단계 U-Net (채널 64·128), 조건 = 시간 임베딩 + 관측 조건 (FiLM)."""

    def __init__(self, cond: int, ch=(64, 128), tdim: int = 64):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, 128), nn.Mish(), nn.Linear(128, tdim))
        c = cond + tdim
        a, b = ch
        self.d1 = nn.ModuleList([ResBlock1d(4, a, c), ResBlock1d(a, a, c)])
        self.down = nn.Conv1d(a, a, 3, stride=2, padding=1)
        self.d2 = nn.ModuleList([ResBlock1d(a, b, c), ResBlock1d(b, b, c)])
        self.mid = ResBlock1d(b, b, c)
        self.up = nn.ConvTranspose1d(b, b, 4, stride=2, padding=1)
        self.u1 = nn.ModuleList([ResBlock1d(b + a, a, c), ResBlock1d(a, a, c)])
        self.final = nn.Conv1d(a, 4, 1)

    def forward(self, x, t, cond):              # x (B, 4, H)
        c = torch.cat([self.temb(sinusoidal(t, self.tdim)), cond], -1)
        h = x
        for blk in self.d1:
            h = blk(h, c)
        skip = h
        h = self.down(h)
        for blk in self.d2:
            h = blk(h, c)
        h = self.mid(h, c)
        h = self.up(h)[..., :skip.shape[-1]]
        h = torch.cat([h, skip], 1)
        for blk in self.u1:
            h = blk(h, c)
        return self.final(h)


class DiffusionRes(ResidualNet):
    """Diffusion 잔차: 관측 n_obs 프레임 조건, 노이즈 예측 DDPM(train_steps단계), DDIM 추론, 게이트 머리 따로."""

    kind = 'diffusion'

    def __init__(self, H: int = 16, n_obs: int = 2, cond: int = 128, train_steps: int = 100):
        super().__init__()
        self.H, self.n_obs, self.T = H, n_obs, train_steps
        self.enc = CondEncoder(cond)
        self.unet = TemporalUNet(cond * n_obs)
        self.gate = nn.Sequential(nn.Linear(cond * n_obs, 64), nn.Mish(), nn.Linear(64, 1))
        betas = cosine_betas(train_steps)
        self.register_buffer('ab', torch.cumprod(1 - betas, 0))

    def cond(self, x):                          # x (B, n_obs, 61)
        return torch.cat([self.enc(x[:, i]) for i in range(x.shape[1])], -1)

    def loss(self, x, y, mask, g, w):
        c = self.cond(x)
        B = x.shape[0]
        t = torch.randint(0, self.T, (B,), device=x.device)
        noise = torch.randn_like(y)
        ab = self.ab[t][:, None, None]
        xt = ab.sqrt() * y + (1 - ab).sqrt() * noise
        eps = self.unet(xt.transpose(1, 2), t, c).transpose(1, 2)
        mse = masked_mean((eps - noise) ** 2 * w[:, None, None], mask) / w.mean().clamp(min=1e-6)
        lg = self.gate_loss(self.gate(c).squeeze(-1), g, w)
        return mse + 0.1 * lg, {'mse': float(mse.detach()), 'gate': float(lg.detach())}

    @torch.no_grad()
    def predict(self, x, samples: int = 8, steps: int = 10, generator: torch.Generator | None = None, **kw):
        """DDIM(eta 0) steps단계, 입력마다 samples개 → (B, K, H, 4) [-1, 1]."""
        c = self.cond(x)
        B, K = x.shape[0], samples
        cK = c.repeat_interleave(K, 0)
        z = torch.randn((B * K, 4, self.H), generator=generator, device=x.device)
        ts = torch.linspace(self.T - 1, 0, steps, device=x.device).round().long()
        x0 = z
        for i, t in enumerate(ts):
            ab = self.ab[t]
            eps = self.unet(z, t.expand(B * K), cK)
            x0 = ((z - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i + 1 < len(ts):
                ab_prev = self.ab[ts[i + 1]]
                eps = (z - ab.sqrt() * x0) / (1 - ab).sqrt()
                z = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x0.transpose(1, 2).reshape(B, K, self.H, 4), self.gate(c).squeeze(-1)


def build(cfg: dict) -> ResidualNet:
    m, H = cfg['model'], cfg['H']
    if m in ('mlp', 'chunk_mlp'):
        return MLPRes(H, cfg.get('hidden', 256), cfg.get('layers', 2), cfg.get('n_obs', 1))
    if m == 'act':
        return ACTRes(H, cfg.get('d', 64), kl_weight=cfg.get('kl_weight', 10.0))
    if m == 'diffusion':
        return DiffusionRes(H, cfg.get('n_obs', 2), train_steps=cfg.get('diffusion_steps', 100))
    raise ValueError(f'모델 이름: {m} (가능: {", ".join(MODELS)})')
