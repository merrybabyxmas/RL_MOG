# ============================================================
# train_shared_signedmix_humanoid_signeddensity_v3.py
#   - Shared-μ Signed GMM SAC (No w_k)
#   - GMM-style μ initialization (var≈0.1) & balanced a_k
#   - Dual-state visualization: Positive & Negative coexist
# ============================================================
import os
os.environ["MUJOCO_GL"] = "egl"

import math, json, copy, random
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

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
    k_pairs: int = 16          # 총 pair 수 (각 pair는 같은 μ에서 pos/neg 공존)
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

    lambda_ab: float = 1.0
    lambda_mu: float = 0.25
    resp_temp: float = 1.0
    rew_scale: float = 0.01

    max_steps: int = 5_000_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 1
    buffer_size: int = 1_000_000
    eval_episodes: int = 3
    video_fps: int = 30
    half_res_video: bool = False

    save_dir: str = "./runs/signed_mix_sac_v7_no_w"
    run_name: str = "Humanoid_signed_mix_sac_signeddensity_v3"
    seed: int = 42


# ============================================================
# 🧱 Attention blocks
# ============================================================
class AttentionLayer(nn.Module):
    def __init__(self, d_in, d_model, n_heads=4):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.proj(x)
        a, _ = self.attn(h, h, h)
        h = self.n1(h + a)
        return self.n2(h + self.ff(h))


class AttentionBlock(nn.Module):
    def __init__(self, n_layers, d_in, d_model):
        super().__init__()
        self.first = AttentionLayer(d_in, d_model)
        self.mains = nn.ModuleList([AttentionLayer(d_model, d_model) for _ in range(n_layers - 1)])

    def forward(self, x):
        h = self.first(x)
        for m in self.mains:
            h = m(h)
        return h


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.q, self.k, self.v = [nn.Linear(d_model, d_model) for _ in range(3)]
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, S, A):
        q, k, v = self.q(A), self.k(S), self.v(S)
        out, _ = self.attn(q, k, v)
        h = self.n1(A + out)
        return self.n2(h + self.ff(h))


# ============================================================
# 🎯 Shared-μ Signed Mixture Policy
# ============================================================
class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model) * 0.02)

    def forward(self, B):
        return self.tokens.unsqueeze(0).expand(B, -1, -1)


class SharedMixturePolicy(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A, D = cfg.k_pairs, cfg.act_dim, cfg.d_model
        self.state_enc = AttentionBlock(cfg.n_layers, cfg.obs_dim, D)
        self.pair_tokens = ActionEmbeddings(K, D)
        self.cross = CrossAttentionBlock(D)
        self.head_mu = nn.Linear(D, A)
        self.head_logstd = nn.Linear(D, A)
        self.head_a = nn.Linear(D, 1)
        self._init_heads_spread()

    # ============================================================
    # GMM-like initialization (var ≈ 0.1, a_k ≈ 0.5)
    # ============================================================

    # ============================================================
    # GMM-like initialization (var ≈ 0.1, a_k ≈ 0.5)
    # ============================================================
    def _init_heads_spread(self):
        with torch.no_grad():
            K, A, D = self.cfg.k_pairs, self.cfg.act_dim, self.cfg.d_model
            side = int(math.ceil(math.sqrt(K)))

            # ✅ 넓은 grid: [-6,6]
            coords = torch.linspace(-6.0, 6.0, side)
            grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij"), dim=-1).view(-1, 2)[:K]

            mu_bias = torch.zeros(K, A)
            mu_bias[:, :2] = grid + torch.randn_like(grid) * 0.1
            if A > 2:
                mu_bias[:, 2:] = torch.randn(K, A - 2) * 0.02

            padded = F.pad(mu_bias, (0, D - A))
            self.pair_tokens.tokens.data.copy_(padded)

            self.head_logstd.bias.data.fill_(math.log(1.0))
            self.head_logstd.weight.data.zero_()

            self.head_a.bias.data.uniform_(-0.1, 0.1)
            self.head_a.weight.data.zero_()

            # ✅ 로그 추가
            print("✅ GMM init: μ grid in [-6,6], σ≈0.22 (var≈0.05), a_k≈0.5 balanced")
            print(f"→ side={side}, total components={K}")
            print(f"→ grid coords:\n{grid}")
            print("→ jittered μ (x,y) per component:")
            for i in range(K):
                x, y = mu_bias[i, 0].item(), mu_bias[i, 1].item()
                print(f"   μ[{i:02d}] = ({x:+.3f}, {y:+.3f})")



    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)
        S = self.state_enc(state)            # (B,1,D)
        P = self.pair_tokens(state.size(0))  # (B,K,D)
        H = self.cross(S, P)                 # (B,K,D)

        # 안전한 shape 보정
        if H.dim() == 4:
            H = H.squeeze(2)
        elif H.dim() == 2:
            H = H.unsqueeze(1)

        mu = self.head_mu(H)                                # (B,K,A)
        log_std = torch.clamp(self.head_logstd(H), -5.0, 2.0)
        a_logit = self.head_a(H).squeeze(-1)               # (B,K)
        return mu, log_std, a_logit

    @staticmethod
    def gaussian_pdf2d_grid(X, Y, mx, my, sx, sy):
        return np.exp(-((X - mx)**2/(2*sx**2) + (Y - my)**2/(2*sy**2))) / (2*np.pi*sx*sy)


# ============================================================
# 🧩 Trainer (dual-state visualization)
# ============================================================
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.env = gym.make(cfg.env_name)
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])
        self.policy = SharedMixturePolicy(cfg).to(cfg.device)

        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "pdf"), exist_ok=True)
        self.pdf_dir = os.path.join(self.run_dir, "pdf")

    @torch.no_grad()
    def visualize_dual_state(self, step: int):
        """
        Dual-state overlay:
          Z_pos(x,y) = Σ_k a_k N(μ_k, σ_k)
          Z_neg(x,y) = Σ_k (1-a_k) N(μ_k, σ_k)
        같은 Axes에 빨강/파랑 surface를 반투명 중첩.
        """
        cfg = self.cfg
        dummy = torch.zeros((1, cfg.obs_dim), device=cfg.device)
        mu, log_std, a_logit = self.policy.forward(dummy)
        a = torch.sigmoid(a_logit)[0].cpu().numpy()     # (K,)
        mu = mu[0].cpu().numpy()                        # (K,A)
        log_std = log_std[0].cpu().numpy()              # (K,A)
        K = cfg.k_pairs

        x = np.linspace(-2.0, 2.0, 400)
        y = np.linspace(-2.0, 2.0, 400)
        X, Y = np.meshgrid(x, y)
        Z_pos, Z_neg = np.zeros_like(X), np.zeros_like(X)

        for k in range(K):
            mx, my = mu[k, 0], mu[k, 1]
            sx, sy = math.exp(log_std[k, 0]), math.exp(log_std[k, 1])
            pdf = SharedMixturePolicy.gaussian_pdf2d_grid(X, Y, mx, my, sx, sy)
            Z_pos += a[k] * pdf
            Z_neg += (1.0 - a[k]) * pdf

        # 같은 스케일로 비교되도록 정규화
        if Z_pos.max() > 0: Z_pos = Z_pos / Z_pos.max()
        if Z_neg.max() > 0: Z_neg = Z_neg / Z_neg.max()

        # ---------- 3D overlay ----------
        fig = plt.figure(figsize=(9,7))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y,  Z_pos, cmap='Reds',  alpha=0.65, linewidth=0, antialiased=True)
        ax.plot_surface(X, Y, -Z_neg, cmap='Blues', alpha=0.65, linewidth=0, antialiased=True)
        ax.scatter(mu[:,0], mu[:,1], np.zeros(K), c='k', marker='x', s=40)
        ax.set_title(f"Dual-State Signed GMM (pos:red / neg:blue) — step {step}")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("density (+red / −blue)")
        ax.set_zlim(-1.0, 1.0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.pdf_dir, f"dualstate_surface_{step}.png"), dpi=220)
        plt.close()

        # ---------- 2D overlay contour ----------
        plt.figure(figsize=(7,6))
        plt.contourf(X, Y,  Z_pos, levels=60, cmap='Reds',  alpha=0.6)
        plt.contourf(X, Y, -Z_neg, levels=60, cmap='Blues', alpha=0.6)
        plt.scatter(mu[:,0], mu[:,1], c='k', marker='x', s=50)
        plt.title(f"Dual-State Overlay Contour (pos:red / neg:blue) — step {step}")
        plt.xlabel("x"); plt.ylabel("y"); plt.axis('equal')
        plt.tight_layout()
        plt.savefig(os.path.join(self.pdf_dir, f"dualstate_contour_{step}.png"), dpi=220)
        plt.close()

        print(f"📊 Saved dual-state surfaces/contours → step {step}")
        
    @torch.no_grad()
    def visualize_dual_state_initial(self):
        cfg = self.cfg
        pol = self.policy
        K = cfg.k_pairs

        # ---- 초기 μ (pair_tokens에서 직접 가져옴) ----
        mu = pol.pair_tokens.tokens[:, :cfg.act_dim].detach().cpu().numpy()
        log_std_bias = pol.head_logstd.bias.detach().cpu().numpy()
        a_logit_bias = pol.head_a.bias.detach().cpu().numpy()

        # ✅ head_a.bias가 스칼라일 경우 broadcast
        if a_logit_bias.shape[0] == 1:
            a_logit_bias = np.repeat(a_logit_bias, K)

        # ---- sigmoid(a_logit)으로 확률화 ----
        a = 1 / (1 + np.exp(-a_logit_bias))

        # ---- 2D 그리드 생성 ----
        x = np.linspace(-8, 8, 400)
        y = np.linspace(-8, 8, 400)
        X, Y = np.meshgrid(x, y)
        Z_pos, Z_neg = np.zeros_like(X), np.zeros_like(X)

        # ---- PDF 계산 ----
        for k in range(K):
            mx, my = mu[k, 0], mu[k, 1]
            sx = sy = math.exp(log_std_bias[0])  # 모든 component 동일 σ
            pdf = np.exp(-((X - mx)**2 + (Y - my)**2)/(2*sx**2)) / (2*np.pi*sx*sy)
            Z_pos += a[k] * pdf
            Z_neg += (1 - a[k]) * pdf

        Z_pos /= Z_pos.max() if Z_pos.max() != 0 else 1
        Z_neg /= Z_neg.max() if Z_neg.max() != 0 else 1

        # ---- 3D 시각화 ----
        fig = plt.figure(figsize=(9,7))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y,  Z_pos, cmap='Reds',  alpha=0.65)
        ax.plot_surface(X, Y, -Z_neg, cmap='Blues', alpha=0.65)
        ax.scatter(mu[:,0], mu[:,1], np.zeros(K), c='k', marker='x', s=40)
        ax.set_title("🔹 Initial Signed GMM (pre-forward, pos:red / neg:blue)")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("density (+red / −blue)")
        ax.set_zlim(-1.0, 1.0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.pdf_dir, "initial_dualstate_surface.png"), dpi=220)
        plt.close()

        # ---- 2D overlay ----
        plt.figure(figsize=(7,6))
        plt.contourf(X, Y,  Z_pos, levels=60, cmap='Reds', alpha=0.6)
        plt.contourf(X, Y, -Z_neg, levels=60, cmap='Blues', alpha=0.6)
        plt.scatter(mu[:,0], mu[:,1], c='k', marker='x', s=50)
        plt.title("🔹 Initial Dual-State Overlay (before forward)")
        plt.xlabel("x"); plt.ylabel("y"); plt.axis('equal')
        plt.tight_layout()
        plt.savefig(os.path.join(self.pdf_dir, "initial_dualstate_contour.png"), dpi=220)
        plt.close()

        print(f"📊 Saved initial signed density (pre-forward) visualization")




# ============================================================
# 🚀 Main (demo: just visualize init)
# ============================================================
def main():
    cfg = CFG()
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)

    trainer = Trainer(cfg)
    # 🔹 완전 초기화 상태 시각화 (forward 전)
    trainer.visualize_dual_state_initial()
    # 🔹 이후 forward 기반 시각화
    trainer.visualize_dual_state(step=1)

if __name__ == "__main__":
    main()
