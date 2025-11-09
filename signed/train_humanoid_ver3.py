# ============================================================
# signed_mixture_sac_humanoid_v3.py
#  - Shared-μ Signed Mixture (α/β pair), responsibility + advantage shaping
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


# ============================================================
# 🔧 Config
# ============================================================
@dataclass
class CFG:
    # ▶ 기본 환경
    env_name: str = "Humanoid-v4"

    # ▶ 모델/학습 설정
    batch_size: int = 512
    d_model: int = 512
    n_layers: int = 4
    n_pairs: int = 16                 # (α_k, β_k) 쌍의 개수 (K)

    # ▶ env dims (Env 생성 후 갱신)
    obs_dim: int = 376
    act_dim: int = 17

    device: str = "cuda:1" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2
    target_entropy_scale: float = 1.0  # target_entropy = -act_dim * scale

    max_steps: int = 3_000_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    buffer_size: int = 1_000_000

    # ▶ 저장 경로
    save_dir: str = "./runs/signed_mix_sac_v3"
    run_name: str = "Humanoid_v4_signedmix_v3"
    seed: int = 42

    # ▶ 비디오/로그 옵션
    eval_episodes: int = 3
    video_fps: int = 30
    half_res_video: bool = False

    # ▶ pruning 스케줄 (EMA 기반 전역 마스크에 사용)
    base_threshold: float = 0.40
    min_threshold: float = 0.10
    decay_rate: float = 0.99998      # τ_t = max(base_threshold * decay_rate^t, min_threshold)

    # ▶ 보조 손실 계수
    lambda_pair: float = 0.10        # responsibility-weighted dominance shaping
    lambda_ent: float  = 1e-3        # α/β entropy 완화(포화 방지)
    ema_momentum: float = 0.99       # pair dominance EMA


# ============================================================
# 🧠 Attention Modules
# ============================================================
class AttentionLayer(nn.Module):
    def __init__(self, d_in, d_model, n_heads=4):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model)
        )
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B,1,D)
        h = self.proj(x)
        attn, _ = self.attn(h, h, h)
        h = self.norm1(h + attn)
        return self.norm2(h + self.ff(h))


class AttentionBlock(nn.Module):
    def __init__(self, n_layers, d_in, d_model):
        super().__init__()
        self.layers = nn.ModuleList([
            AttentionLayer(d_in if i == 0 else d_model, d_model) for i in range(n_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.q, self.k, self.v = [nn.Linear(d_model, d_model) for _ in range(3)]
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, S, A):
        # S: (B, S_s, D), A: (B, K, D)
        h2, _ = self.attn(self.q(A), self.k(S), self.v(S))
        h = self.norm1(A + h2)
        return self.norm2(h + self.ff(h))


# ============================================================
# 🎯 Policy: Shared-μ Signed Mixture (α/β pairs) + Responsibility + EMA Pruning
# ============================================================
class PolicyNetwork(nn.Module):
    """
    Pair k:
      • μ_k : 공유 mean
      • σ_{αk}, σ_{βk} : 독립 std
      • α_k ≥ 0, β_k ≤ 0,  쌍 내 정규화로 α_k + |β_k| = 1
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A = cfg.n_pairs, cfg.act_dim

        # ===== State / Action token encoders =====
        self.state_attn = AttentionBlock(cfg.n_layers, cfg.obs_dim, cfg.d_model)

        # μ-embedding 초기화: 균일 grid 근처
        grid = torch.linspace(-1.0, 1.0, K)
        self.action_tokens = nn.Parameter(grid.unsqueeze(1).repeat(1, cfg.d_model) * 0.1)

        self.action_attn = AttentionBlock(cfg.n_layers, cfg.d_model, cfg.d_model)
        self.cross = CrossAttentionBlock(cfg.d_model)

        # per-pair head output: μ(A), logσ_α(A), logσ_β(A), α_raw(1), β_raw(1)
        self.head = nn.Linear(cfg.d_model, 3*A + 2)

        # ===== Symmetric init =====
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            # σ_α, σ_β 동일하게 시작 (≈0.3)
            self.head.bias[A:2*A] = -1.2
            self.head.bias[2*A:3*A] = -1.2
            # α_raw, β_raw → 같은 양으로 시작 (softplus 정규화로 0.5/0.5가 됨)
            self.head.bias[3*A] = math.log(0.5)
            self.head.bias[3*A + 1] = math.log(0.5)

        # 전역 프루닝 마스크 버퍼 (Trainer가 갱신)
        self._init_buffers()

    def _init_buffers(self):
        K = self.cfg.n_pairs
        self.register_buffer("prune_mask_buffer", torch.ones(K))  # 1이면 사용

    def set_prune_mask(self, mask_1d: torch.Tensor):
        self.prune_mask_buffer = mask_1d.detach().to(self.prune_mask_buffer.device)

    # ------------------------------------------------------------
    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)  # (B,1,obs)
        S = self.state_attn(state)     # (B,1,D)
        B = S.size(0)
        A_tokens = self.action_attn(self.action_tokens.unsqueeze(0).expand(B, -1, -1))  # (B,K,D)
        A_ = self.cross(S, A_tokens)   # (B,K,D)
        return self.head(A_)           # (B,K, 3A+2)

    # ------------------------------------------------------------
    def split_params(self, params):
        A = self.cfg.act_dim
        μ = params[..., : A]
        logσ_α = torch.clamp(params[..., A:2*A], -5, 2)
        logσ_β = torch.clamp(params[..., 2*A:3*A], -5, 2)
        α_raw = params[..., 3*A]
        β_raw = params[..., 3*A+1]
        return μ, logσ_α, logσ_β, α_raw, β_raw

    # ------------------------------------------------------------
    def compute_weights(self, α_raw, β_raw):
        # 쌍 내 정규화: α + |β| = 1 (collapse 방지, 안정)
        p = F.softplus(α_raw)          # ≥0
        n = F.softplus(β_raw)          # ≥0
        z = (p + n).clamp_min(1e-8)
        α = p / z                      # [0,1]
        β = -(n / z)                   # [-1,0]
        return α, β

    # ------------------------------------------------------------
    def threshold_mask(self, α, β, step):
        cfg = self.cfg
        τ = max(cfg.base_threshold * (cfg.decay_rate ** step), cfg.min_threshold)
        # |β| - α 가 너무 크면 제외
        mask = ((β.abs() - α) < τ).float()
        return mask, τ

    # ------------------------------------------------------------
    def gaussian_pdf(self, x, mu, log_std):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        var = torch.exp(2 * log_std)
        norm = 1.0 / torch.sqrt(2 * math.pi * var)
        return (norm * torch.exp(-0.5 * (x - mu) ** 2 / var)).prod(-1)

    # ------------------------------------------------------------
    def sample_action(self, state, deterministic: bool = False, step: int = 0):
        params = self.forward(state)
        μ, logσ_α, logσ_β, α_raw, β_raw = self.split_params(params)
        α, β = self.compute_weights(α_raw, β_raw)

        # pair weight for selecting k (쌍 내부 합은 1이므로 α+|β| = 1)
        w = (α + β.abs()).clamp_min(1e-12)
        w = w / (w.sum(-1, keepdim=True) + 1e-12)

        # (1) 현 단계의 threshold 마스크, (2) 전역 EMA 마스크 모두 적용
        mask_step, _ = self.threshold_mask(α, β, step)       # (B,K)
        global_mask = self.prune_mask_buffer.view(1, -1)     # (1,K)
        w = w * mask_step * global_mask
        w = w / (w.sum(-1, keepdim=True) + 1e-12)

        if deterministic:
            idx = torch.argmax(w, dim=-1)
            a = μ[torch.arange(μ.size(0), device=μ.device), idx, :]
            return a, torch.zeros(μ.size(0), device=μ.device)

        B, K, A = μ.shape
        # mixture index (Gumbel-Top1)
        g = -torch.log(-torch.log(torch.rand_like(w) + 1e-8) + 1e-8)
        logits = torch.log(w + 1e-8) + g
        onehot = F.one_hot(torch.argmax(logits, dim=-1), num_classes=K).float()

        # sample from α or β side (shared μ, independent σ)
        eps_α = torch.randn(B, K, A, device=μ.device)
        eps_β = torch.randn(B, K, A, device=μ.device)
        samples_α = μ + torch.exp(logσ_α) * eps_α
        samples_β = μ - torch.exp(logσ_β) * eps_β
        
        
        
        
        side_prob = (α / (α + β.abs() + 1e-12)).unsqueeze(-1)   # (B,K,1)
        side = (torch.rand_like(side_prob) < side_prob).float()
        samples = side * samples_α + (1 - side) * samples_β

        a = torch.einsum("bk,bka->ba", onehot, samples)

        # log_pi
        pdf_α = self.gaussian_pdf(a, μ, logσ_α)
        pdf_β = self.gaussian_pdf(a, μ, logσ_β)
        pair_pdf = α * pdf_α + β.abs() * pdf_β
        mix_pdf = torch.sum(w * pair_pdf, dim=-1) + 1e-12
        log_pi = torch.log(mix_pdf)
        return a, log_pi

    # ------------------------------------------------------------
    @torch.no_grad()
    def responsibilities(self, state, action):
        """
        state: (B,obs), action: (B,act)
        return: resp (B,K) — α·Nα + |β|·Nβ 를 k별 정규화 (그 행동에 대한 pair 책임도)
        """
        if state.dim() == 2: state = state.unsqueeze(1)
        params = self.forward(state)                             # (B,K,3A+2)
        μ, logσ_α, logσ_β, α_raw, β_raw = self.split_params(params)
        α, β = self.compute_weights(α_raw, β_raw)                # (B,K)

        a = action
        if a.dim() == 2: a = a.unsqueeze(1)                      # (B,1,A)
        var_a = torch.exp(2*logσ_α); var_b = torch.exp(2*logσ_β)
        norm_a = 1.0 / torch.sqrt(2*math.pi*var_a)
        norm_b = 1.0 / torch.sqrt(2*math.pi*var_b)
        pdf_a = (norm_a * torch.exp(-0.5*(a-μ)**2/var_a)).prod(-1)   # (B,K)
        pdf_b = (norm_b * torch.exp(-0.5*(a-μ)**2/var_b)).prod(-1)
        pair_mix = α * pdf_a + β.abs() * pdf_b                   # (B,K)
        resp = pair_mix / (pair_mix.sum(-1, keepdim=True) + 1e-12)
        return resp.clamp_min(1e-12)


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
# 🛠️ Util
# ============================================================
def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# 🧩 Trainer
# ============================================================
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg

        # ===== Env =====
        self.env = gym.make(cfg.env_name)
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.shape[0]
        cfg.obs_dim, cfg.act_dim = obs_dim, act_dim

        # ===== Models =====
        self.policy = PolicyNetwork(cfg).to(cfg.device)
        self.critic = Critic(obs_dim, act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic).to(cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), requires_grad=True, device=cfg.device)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        # ===== Buffer =====
        self.buffer = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size, cfg.device)

        # ===== Saver/Logger =====
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "videos"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "ckpts"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "pdf"), exist_ok=True)
        self.pdf_dir = os.path.join(self.run_dir, "pdf")

        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        # 파라미터 수 기록
        p_pol_total, p_pol_tr = count_params(self.policy)
        p_cri_total, p_cri_tr = count_params(self.critic)
        info_lines = [
            f"env_name: {cfg.env_name}",
            f"device: {cfg.device}",
            f"obs_dim: {cfg.obs_dim}, act_dim: {cfg.act_dim}",
            f"policy params total/trainable: {p_pol_total:,} / {p_pol_tr:,}",
            f"critic params total/trainable: {p_cri_total:,} / {p_cri_tr:,}",
            f"start/update_after/update_every: {cfg.start_steps} / {cfg.update_after} / {cfg.update_every}",
            f"batch_size={cfg.batch_size}, d_model={cfg.d_model}, n_layers={cfg.n_layers}, n_pairs={cfg.n_pairs}",
            f"lrs: actor={cfg.lr_actor}, critic={cfg.lr_critic}, alpha={cfg.lr_alpha}",
            f"threshold: base={cfg.base_threshold}, min={cfg.min_threshold}, decay_rate={cfg.decay_rate}",
            f"λ_pair={cfg.lambda_pair}, λ_ent={cfg.lambda_ent}, ema_mom={cfg.ema_momentum}",
        ]
        print("\n".join(["🚀 Trainer initialized"] + info_lines))
        with open(os.path.join(self.run_dir, "info.txt"), "w") as f:
            f.write("\n".join(info_lines) + "\n")

        self.train_log, self.eval_log = [], []
        self.best_eval = -float("inf")

        # pair dominance EMA (K,)
        self.pair_dom_ema = torch.zeros(cfg.n_pairs, device=cfg.device)

    # ------------------------------------------------------------
    @torch.no_grad()
    def visualize_pdf(self, step: int):
        """
        pos/neg/signed 시각화 + 통계 로그 저장
        """
        cfg = self.cfg
        pdf_dir = self.pdf_dir
        os.makedirs(pdf_dir, exist_ok=True)

        dummy_state = torch.zeros((1, cfg.obs_dim), device=cfg.device)
        params = self.policy.forward(dummy_state)
        μ, logσ_α, logσ_β, α_raw, β_raw = self.policy.split_params(params)
        α, β = self.policy.compute_weights(α_raw, β_raw)
        μ, logσ_α, logσ_β = μ[0].cpu(), logσ_α[0].cpu(), logσ_β[0].cpu()
        α, β = α[0].cpu(), β[0].cpu()

        μ_np = μ.numpy()
        σ_α = np.exp(logσ_α.numpy())
        σ_β = np.exp(logσ_β.numpy())

        x = np.linspace(-2, 2, 300)
        y = np.linspace(-2, 2, 300)
        X, Y = np.meshgrid(x, y)

        Z_pos = np.zeros_like(X)
        Z_neg = np.zeros_like(X)
        Z_signed = np.zeros_like(X)

        for i in range(cfg.n_pairs):
            mx, my = μ_np[i, 0], μ_np[i, 1]
            sx_α, sy_α = σ_α[i, 0], σ_α[i, 1]
            sx_β, sy_β = σ_β[i, 0], σ_β[i, 1]
            α_i = float(α[i])
            β_i = float(β[i])

            # (쌍 내부) 면적 정규화는 compute_weights에서 이미 α+|β|=1
            pdf_pos = np.exp(-((X - mx)**2 / (2*sx_α**2) + (Y - my)**2 / (2*sy_α**2))) / (2*np.pi*sx_α*sy_α)
            pdf_neg = np.exp(-((X - mx)**2 / (2*sx_β**2) + (Y - my)**2 / (2*sy_β**2))) / (2*np.pi*sx_β*sy_β)

            Z_pos += α_i * pdf_pos
            Z_neg += abs(β_i) * pdf_neg
            Z_signed += (α_i * pdf_pos) - (abs(β_i) * pdf_neg)

        # ===== 통계 로그 =====
        pos_mean = float(np.mean(Z_pos));  pos_var = float(np.var(Z_pos));  pos_peak = float(np.max(Z_pos))
        neg_mean = float(np.mean(Z_neg));  neg_var = float(np.var(Z_neg));  neg_peak = float(np.max(Z_neg))
        signed_symmetry = float(np.mean(np.abs(Z_pos - Z_neg)) / (np.mean(np.abs(Z_pos + Z_neg)) + 1e-8))

        log_entry = {
            "step": step,
            "pos_mean": pos_mean, "pos_var": pos_var, "pos_peak": pos_peak,
            "neg_mean": neg_mean, "neg_var": neg_var, "neg_peak": neg_peak,
            "signed_symmetry": signed_symmetry,
        }
        log_path = os.path.join(pdf_dir, "pdf_stats_log.json")
        prev_logs = []
        if os.path.exists(log_path):
            try:
                with open(log_path, "r") as f: prev_logs = json.load(f)
            except Exception: prev_logs = []
        prev_logs.append(log_entry)
        with open(log_path, "w") as f:
            json.dump(prev_logs[-200:], f, indent=2)

        # ===== 3D Plot 저장 =====
        for name, Z, title in [
            ("pdf_pos", Z_pos, f"Positive GMM PDF (step {step})"),
            ("pdf_neg", -Z_neg, f"Negative GMM PDF (step {step})"),
            ("pdf_signed", Z_signed, f"Signed GMM PDF (step {step})")
        ]:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_surface(X, Y, Z, cmap="coolwarm", linewidth=0, antialiased=True)
            ax.set_zlim(-np.max(np.abs(Z_signed)) * 1.05, np.max(np.abs(Z_signed)) * 1.05)
            ax.set_title(title)
            ax.set_xlabel("dim[0]"); ax.set_ylabel("dim[1]")
            ax.set_zlabel("Density" if name != "pdf_signed" else "Signed Density")
            plt.tight_layout()
            plt.savefig(os.path.join(pdf_dir, f"{name}_{step}.png"))
            plt.close()

        print(f"📈 Saved α/β/signed PDFs & stats → {pdf_dir}/ (step={step})")
        print(f"    pos_mean={pos_mean:.4f}, pos_var={pos_var:.4f}, neg_mean={neg_mean:.4f}, neg_var={neg_var:.4f}")

    # ------------------------------------------------------------
    def plot_train_rewards(self):
        rewards = [log["reward"] for log in self.train_log if "reward" in log]
        if len(rewards) < 5: return
        plt.figure(figsize=(7, 5))
        plt.plot(rewards, label="Episode Reward", color="steelblue")
        plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title("Training Reward over Episodes")
        plt.grid(True, linestyle="--", alpha=0.5); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "train_rewards.png")); plt.close()

    def plot_eval_returns(self):
        if len(self.eval_log) == 0: return
        steps = [e["step"] for e in self.eval_log]
        returns = [e["avg_return"] for e in self.eval_log]
        stds = [e["std_return"] for e in self.eval_log]
        plt.figure(figsize=(7, 5))
        plt.plot(steps, returns, color="darkorange", label="Eval avg return")
        plt.fill_between(steps, np.array(returns) - np.array(stds), np.array(returns) + np.array(stds), color="orange", alpha=0.2)
        plt.xlabel("Step"); plt.ylabel("Avg Return"); plt.title("Evaluation Return over Steps")
        plt.grid(True, linestyle="--", alpha=0.5); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "eval_returns.png")); plt.close()

    # ------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, episodes=None, record_video=True, step=None):
        cfg = self.cfg
        if episodes is None: episodes = cfg.eval_episodes
        returns = []; video_dir = os.path.join(self.run_dir, "videos")

        for ep in range(episodes):
            eval_env = gym.make(cfg.env_name, render_mode="rgb_array" if record_video else None)
            obs, info = eval_env.reset(seed=cfg.seed)
            done, trunc, total_r = False, False, 0.0
            frames = []
            while not (done or trunc):
                obs_t = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                act, _ = self.policy.sample_action(obs_t, deterministic=True, step=step or 0)
                act = act.detach().cpu().numpy()[0]
                obs, r, done, trunc, _ = eval_env.step(act)
                total_r += r
                if record_video:
                    frame = eval_env.render()
                    if cfg.half_res_video: frame = frame[::2, ::2]
                    frames.append(frame)
            returns.append(total_r)
            if record_video and step is not None:
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, f"eval_step_{step}_ep{ep}.mp4")
                imageio.mimsave(video_path, frames, fps=cfg.video_fps)
                print(f"🎥 Saved video: {video_path}")
            eval_env.close()

        avg_r, std_r = float(np.mean(returns)), float(np.std(returns))
        print(f"[EVAL] step={step if step is not None else -1} avg={avg_r:.1f} ± {std_r:.1f}")
        self.eval_log.append({"step": step if step is not None else -1, "avg_return": avg_r, "std_return": std_r})
        with open(os.path.join(self.run_dir, "eval_log.json"), "w") as f:
            json.dump(self.eval_log, f, indent=2)

        if avg_r > self.best_eval:
            self.best_eval = avg_r
            torch.save(self.policy.state_dict(), os.path.join(self.run_dir, "best_policy.pt"))
            print(f"💾 Saved new best model (avg={avg_r:.2f})")

        self.visualize_pdf(step or -1)
        self.plot_train_rewards()
        self.plot_eval_returns()
        return avg_r

    # ------------------------------------------------------------
    def update(self, batch, step):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # ----- Critic update -----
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

        # ----- Actor update (SAC 기본) -----
        a_pi, log_pi = self.policy.sample_action(s, step=step)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha * log_pi - q_pi).mean()

        # ----- Advantage sign (TD-error) -----
        with torch.no_grad():
            q_now = torch.min(*self.critic(s, a)).squeeze(-1)         # (B,)
            a2_tmp, logp2_tmp = self.policy.sample_action(sn, step=step)
            tq1_tmp, tq2_tmp = self.target(sn, a2_tmp)
            v_next = (torch.min(tq1_tmp, tq2_tmp).squeeze(-1) - alpha * logp2_tmp)
            y_now = r + cfg.gamma * (1.0 - d) * v_next
            td_err = (y_now - q_now)                                  # (B,)
            adv_sign = torch.sign(td_err).unsqueeze(1)                # (B,1) in {-1,0,1}

        # ----- 책임도(responsibility) -----
        with torch.no_grad():
            resp = self.policy.responsibilities(s, a)                 # (B,K)

        # ----- 현재 α,β, dominance -----
        params_now = self.policy.forward(s)                           # (B,K,3A+2)
        _, _, _, a_raw, b_raw = self.policy.split_params(params_now)
        alpha_now, beta_now = self.policy.compute_weights(a_raw, b_raw)  # (B,K)
        dom_now = (alpha_now - beta_now.abs())                        # (B,K)

        # ----- 보조 손실: adv_sign에 따라 dominance를 밀어주기 -----
        pair_loss = -(resp * adv_sign * dom_now).mean()

        # ----- α/β entropy 완화 -----
        eps = 1e-8
        ent = (alpha_now * (alpha_now + eps).log() +
               beta_now.abs() * (beta_now.abs() + eps).log()).mean()

        policy_loss_total = policy_loss + cfg.lambda_pair * pair_loss + cfg.lambda_ent * ent
        self.opt_actor.zero_grad(set_to_none=True)
        policy_loss_total.backward()
        self.opt_actor.step()

        # ----- Alpha(temperature) update -----
        target_entropy = -cfg.act_dim * cfg.target_entropy_scale
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        # ----- Soft update -----
        self.critic.soft_update(self.target, cfg.tau)

        # ----- EMA 기반 전역 프루닝 마스크 갱신 -----
        with torch.no_grad():
            # 책임도로 가중평균한 batch dominance (K,)
            batch_dom = (resp * dom_now).mean(0)                                  # (K,)
            self.pair_dom_ema.mul_(cfg.ema_momentum).add_((1 - cfg.ema_momentum) * batch_dom)

            # "나쁜" 쪽: (|β|-α) 우세 → dominance < 0
            bad_score = (-self.pair_dom_ema).clamp_min(0.0)                        # (K,)
            τ = max(cfg.base_threshold * (cfg.decay_rate ** step), cfg.min_threshold)
            prune_mask = (bad_score < τ).float()                                   # (K,)
            # 완전 0 방지(샘플링 확률이 완전히 사라지지 않게 아주 작은 keep)
            keep_floor = 1e-2
            prune_mask = torch.where(prune_mask > 0, torch.ones_like(prune_mask),
                                     keep_floor * torch.ones_like(prune_mask))
            self.policy.set_prune_mask(prune_mask)

        # ----- Step-wise log -----
        self.train_log.append({
            "step": int(step),
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "policy_loss_total": float(policy_loss_total.item()),
            "alpha": float(self.log_alpha.exp().item()),
            "mean_dom_ema": float(self.pair_dom_ema.mean().item()),
        })
        with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
            json.dump(self.train_log[-1000:], f, indent=2)

    # ------------------------------------------------------------
    def train(self):
        cfg = self.cfg
        obs, info = self.env.reset(seed=cfg.seed)
        episode_reward = 0.0

        for step in range(1, cfg.max_steps + 1):
            # ----- Collect -----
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
                self.train_log.append({"step": step, "reward": float(episode_reward)})
                with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
                    json.dump(self.train_log[-1000:], f, indent=2)
                obs, info = self.env.reset()
                episode_reward = 0.0

            # ----- Update -----
            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self.update(batch, step)

            # ----- Evaluate & Record Video -----
            if step % cfg.eval_interval == 0:
                self.evaluate(episodes=cfg.eval_episodes, record_video=True, step=step)


# ============================================================
# 🚀 Main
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
