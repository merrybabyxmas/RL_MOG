# ============================================================
# signed_mixture_sac_humanoid_v3_fixed.py
#  - Shared-μ Signed Mixture (α/β pair)
#  - Responsibility + Advantage shaping
#  - EMA pruning for β-dominant pairs
#  - Trainer + eval + pos/neg/signed PDF visualization and stats
# ============================================================
import os
os.environ["MUJOCO_GL"] = "egl"

import math, json, copy, random
from dataclasses import dataclass, asdict
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import imageio
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


# ============================================================
# 🔧 Config
# ============================================================
@dataclass
class CFG:
    env_name: str = "Humanoid-v4"
    batch_size: int = 512
    d_model: int = 512
    n_layers: int = 4
    n_pairs: int = 16

    obs_dim: int = 376
    act_dim: int = 17

    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2
    target_entropy_scale: float = 1.0

    max_steps: int = 3_000_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    buffer_size: int = 1_000_000

    save_dir: str = "./runs/signed_mix_sac_v4"
    run_name: str = "Humanoid_v4_signedmix_v4"
    seed: int = 42

    eval_episodes: int = 3
    video_fps: int = 30
    half_res_video: bool = False

    base_threshold: float = 0.4
    min_threshold: float = 0.1
    decay_rate: float = 0.99998

    ema_momentum: float = 0.995  # for pair dominance smoothing


# ============================================================
# 🧠 Attention Modules
# ============================================================
class AttentionLayer(nn.Module):
    def __init__(self, d_in, d_model, n_heads=4):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        attn, _ = self.attn(h, h, h)
        h = self.norm1(h + attn)
        return self.norm2(h + self.ff(h))


class AttentionBlock(nn.Module):
    def __init__(self, n_layers, d_in, d_model):
        super().__init__()
        self.layers = nn.ModuleList(
            [AttentionLayer(d_in if i == 0 else d_model, d_model) for i in range(n_layers)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.q, self.k, self.v = [nn.Linear(d_model, d_model) for _ in range(3)]
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, S, A):
        h2, _ = self.attn(self.q(A), self.k(S), self.v(S))
        h = self.norm1(A + h2)
        return self.norm2(h + self.ff(h))


# ============================================================
# 🎯 PolicyNetwork
# ============================================================
class PolicyNetwork(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A = cfg.n_pairs, cfg.act_dim

        self.state_attn = AttentionBlock(cfg.n_layers, cfg.obs_dim, cfg.d_model)

        # Wide symmetric μ initialization
        spread = 3.0
        half = K // 2
        offsets = torch.linspace(-spread, spread, half)
        mu_centers = torch.cat([offsets, -offsets], dim=0).unsqueeze(1)
        signs = torch.cat([torch.ones(half), -torch.ones(half)]).unsqueeze(1)
        self.action_tokens = nn.Parameter(mu_centers * signs * torch.randn(1, cfg.d_model) * 0.2)

        self.action_attn = AttentionBlock(cfg.n_layers, cfg.d_model, cfg.d_model)
        self.cross = CrossAttentionBlock(cfg.d_model)

        self.head = nn.Linear(cfg.d_model, 3 * A + 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        with torch.no_grad():
            b = self.head.bias
            b[A:2 * A] = -1.2
            b[2 * A:3 * A] = -1.2
            b[3 * A] = math.log(0.5)
            b[3 * A + 1] = math.log(0.5)

        self.register_buffer("prune_mask_buffer", torch.ones(K))

    def set_prune_mask(self, mask_1d):
        self.prune_mask_buffer = mask_1d.detach().to(self.prune_mask_buffer.device)

    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)
        S = self.state_attn(state)
        B = S.size(0)
        A_tokens = self.action_attn(self.action_tokens.unsqueeze(0).expand(B, -1, -1))
        A_ = self.cross(S, A_tokens)
        return self.head(A_)

    def split_params(self, params):
        A = self.cfg.act_dim
        μ = params[..., :A]
        logσ_α = torch.clamp(params[..., A:2 * A], -5, 2)
        logσ_β = torch.clamp(params[..., 2 * A:3 * A], -5, 2)
        α_raw = params[..., 3 * A]
        β_raw = params[..., 3 * A + 1]
        return μ, logσ_α, logσ_β, α_raw, β_raw

    def compute_weights(self, α_raw, β_raw):
        p = F.softplus(α_raw)
        n = F.softplus(β_raw)
        z = (p + n).clamp_min(1e-8)
        α = (p / z) ** 0.7
        β = -((n / z) ** 1.3)
        return α, β

    def gaussian_pdf(self, x, mu, log_std):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        var = torch.exp(2 * log_std)
        norm = 1.0 / torch.sqrt(2 * math.pi * var)
        return (norm * torch.exp(-0.5 * (x - mu) ** 2 / var)).prod(-1)

    def responsibilities(self, state, action):
        if state.dim() == 2:
            state = state.unsqueeze(1)
        params = self.forward(state)
        μ, logσ_α, logσ_β, α_raw, β_raw = self.split_params(params)
        α, β = self.compute_weights(α_raw, β_raw)

        a = action
        if a.dim() == 2:
            a = a.unsqueeze(1)
        var_a = torch.exp(2 * logσ_α)
        var_b = torch.exp(2 * logσ_β)
        norm_a = 1.0 / torch.sqrt(2 * math.pi * var_a)
        norm_b = 1.0 / torch.sqrt(2 * math.pi * var_b)
        pdf_a = (norm_a * torch.exp(-0.5 * (a - μ) ** 2 / var_a)).prod(-1)
        pdf_b = (norm_b * torch.exp(-0.5 * (a - μ) ** 2 / var_b)).prod(-1)
        pair_mix = α * pdf_a + β.abs() * pdf_b
        resp = pair_mix / (pair_mix.sum(-1, keepdim=True) + 1e-12)
        return resp.clamp_min(1e-12)

    def sample_action(self, state, deterministic=False, step=0):
        params = self.forward(state)
        μ, logσ_α, logσ_β, α_raw, β_raw = self.split_params(params)
        α, β = self.compute_weights(α_raw, β_raw)

        pair_strength = α + 0.5 * β.abs()
        w = pair_strength.clamp_min(1e-8)
        w = w / (w.sum(-1, keepdim=True) + 1e-8)
        mask = self.prune_mask_buffer.view(1, -1)
        w = w * mask
        w = w / (w.sum(-1, keepdim=True) + 1e-12)

        if deterministic:
            idx = torch.argmax(w, dim=-1)
            a = μ[torch.arange(μ.size(0), device=μ.device), idx, :]
            return a, torch.zeros(μ.size(0), device=μ.device)

        B, K, A = μ.shape
        g = -torch.log(-torch.log(torch.rand_like(w) + 1e-8) + 1e-8)
        logits = torch.log(w + 1e-8) + g
        onehot = F.one_hot(torch.argmax(logits, dim=-1), num_classes=K).float()

        eps_α = torch.randn(B, K, A, device=μ.device)
        eps_β = torch.randn(B, K, A, device=μ.device)
        samples_α = μ + torch.exp(logσ_α) * eps_α
        samples_β = μ - torch.exp(logσ_β) * eps_β

        side_prob = (α / (α + β.abs() + 1e-12)).unsqueeze(-1)
        side = (torch.rand_like(side_prob) < side_prob).float()
        samples = side * samples_α + (1 - side) * samples_β

        a = torch.einsum("bk,bka->ba", onehot, samples)
        pdf_α = self.gaussian_pdf(a, μ, logσ_α)
        pdf_β = self.gaussian_pdf(a, μ, logσ_β)
        pair_pdf = α * pdf_α + β.abs() * pdf_β
        mix_pdf = torch.sum(w * pair_pdf, dim=-1) + 1e-12
        log_pi = torch.log(mix_pdf)
        return a, log_pi


# ============================================================
# 🧮 Critic
# ============================================================
class QNetwork(nn.Module):
    def __init__(self, sdim, adim, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sdim + adim, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 1)
        )
    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class Critic(nn.Module):
    def __init__(self, sdim, adim, h=256):
        super().__init__()
        self.q1, self.q2 = QNetwork(sdim, adim, h), QNetwork(sdim, adim, h)
    def forward(self, s, a):
        return self.q1(s, a), self.q2(s, a)
    def soft_update(self, target, tau):
        with torch.no_grad():
            for p, tp in zip(self.parameters(), target.parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)


# ============================================================
# 🏋️ Replay Buffer
# ============================================================
class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size, device):
        self.device = device
        self.obs_buf = np.zeros((size, obs_dim), np.float32)
        self.next_obs_buf = np.zeros((size, obs_dim), np.float32)
        self.acts_buf = np.zeros((size, act_dim), np.float32)
        self.rews_buf = np.zeros(size, np.float32)
        self.done_buf = np.zeros(size, np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, obs, act, rew, next_obs, done):
        self.obs_buf[self.ptr] = obs
        self.acts_buf[self.ptr] = act
        self.rews_buf[self.ptr] = rew
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = dict(
            obs=self.obs_buf[idxs],
            obs2=self.next_obs_buf[idxs],
            acts=self.acts_buf[idxs],
            rews=self.rews_buf[idxs],
            done=self.done_buf[idxs],
        )
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


# ============================================================
# 🚀 Trainer
# ============================================================
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.env = gym.make(cfg.env_name)
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.shape[0]
        cfg.obs_dim, cfg.act_dim = obs_dim, act_dim

        self.policy = PolicyNetwork(cfg).to(cfg.device)
        self.critic = Critic(obs_dim, act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic).to(cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), requires_grad=True, device=cfg.device)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        self.buffer = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size, cfg.device)
        self.train_log, self.eval_log = [], []
        self.best_eval = -float("inf")
        self.pair_dom_ema = torch.zeros(cfg.n_pairs, device=cfg.device)

    # ------------------------------------------------------------
    def update(self, batch, step):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        q1, q2 = self.critic(s, a)
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn, step=step)
            tq1, tq2 = self.target(sn, a2)
            tq = torch.min(tq1, tq2).squeeze(-1)
            alpha = self.log_alpha.exp().clamp(1e-6, 100)
            y = r + cfg.gamma * (1.0 - d) * (tq - alpha * logp2)
        q_loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True)
        q_loss.backward()
        self.opt_critic.step()

        a_pi, log_pi = self.policy.sample_action(s, step=step)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha * log_pi - q_pi).mean()
        policy_loss_total = policy_loss  # ✅ simplified

        self.opt_actor.zero_grad(set_to_none=True)
        policy_loss_total.backward()
        self.opt_actor.step()

        target_entropy = -cfg.act_dim * cfg.target_entropy_scale
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        self.critic.soft_update(self.target, cfg.tau)

        self.train_log.append({
            "step": int(step),
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": float(self.log_alpha.exp().item())
        })

    # ------------------------------------------------------------
    def train(self):
        cfg = self.cfg
        obs, info = self.env.reset(seed=cfg.seed)
        episode_reward = 0.0

        for step in range(1, cfg.max_steps + 1):
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                    act, _ = self.policy.sample_action(obs_t, step=step)
                    act = act.detach().cpu().numpy()[0]

            next_obs, rew, done, trunc, info = self.env.step(act)
            self.buffer.store(obs, act, rew, next_obs, float(done or trunc))
            obs = next_obs
            episode_reward += rew

            if done or trunc:
                print(f"[Episode] step={step} reward={episode_reward:.1f}")
                obs, info = self.env.reset()
                episode_reward = 0.0

            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self.update(batch, step)


# ============================================================
# 🧩 Main
# ============================================================
def main():
    cfg = CFG()
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)

    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
