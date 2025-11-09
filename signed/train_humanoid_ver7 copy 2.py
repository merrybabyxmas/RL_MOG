# ============================================================
# 📦 Signed-GMM SAC (Variance-Adaptive; Positive/Negative-local Shaping)
#   - 보상 부호에 따라 해당 부호 책임도가 큰 pair들만 action 쪽으로 μ 이동
#   - |reward| 클수록 σ 축소(샤프), 작을수록 σ 확대(탐색)
#   - pair_sigma는 실제로 학습(업데이트) 되며 clamp로 붕괴 방지
# ============================================================
import os, math, json, copy, random, time
from dataclasses import dataclass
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
os.environ["MUJOCO_GL"] = "egl"


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
@dataclass
class CFG:
    env_name: str = "Humanoid-v4"
    batch_size: int = 512
    d_model: int = 512
    n_layers: int = 4
    k_pairs: int = 9
    # obs/act dim은 env 생성 후 갱신됨 (기본값은 Humanoid-v4 기준)
    obs_dim: int = 376
    act_dim: int = 17

    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4   # (미사용; 심플 버전)
    gamma: float = 0.99
    tau: float = 0.005

    buffer_size: int = 1_000_000
    max_steps: int = 1_500_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 20_000
    video_interval: int = 20_000
    video_fps: int = 8

    # reward-driven shaping 하이퍼
    beta_mu: float = 0.002     # μ 이동 강도
    beta_alpha: float = 0.01   # α(책임도) 이동 강도
    tau_dist: float = 8.0      # 거리 가중 커널 분산
    var_rate: float = 0.12     # σ 업데이트 강도 (|r|→축소, 작은 r→확대)
    rc_momentum: float = 0.15  # (옵션) 사용 안함

    # 저장 경로
    save_dir: str = "./runs/signed_gmm_var_adaptive"
    run_name: str = "Humanoid_SignedGMM_VarAdaptive"
    seed: int = 42


# ------------------------------------------------------------
# Attention + Policy
# ------------------------------------------------------------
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


class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model) * 0.02)

    def forward(self, B):
        return self.tokens.unsqueeze(0).expand(B, -1, -1)


class SignedMixturePolicy(nn.Module):
    """
    - pair_tokens[:, :2] 는 시각화/국소 shaping 용의 2D μ로 사용
    - head_mu/logstd는 실제 행동생성용 (간단 버전: mixture 중 첫 컴포넌트 샘플)
    - alpha_offset: 각 pair 책임도(α) logit 오프셋
    - pair_sigma: 2D 시각화 평면에서의 σ (학습/업데이트 대상)
    """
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
        self.alpha_offset = nn.Parameter(torch.zeros(K))
        self.pair_sigma = nn.Parameter(torch.full((K, 2), 1.0))  # trainable σ (2D)
        self._init_spread_grid()

    def _init_spread_grid(self):
        K, D = self.cfg.k_pairs, self.cfg.d_model
        side = int(math.ceil(math.sqrt(K)))
        coords = torch.linspace(-3.0, 3.0, side)
        grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij"), dim=-1).view(-1, 2)[:K]
        with torch.no_grad():
            self.pair_tokens.tokens[:, :2].copy_(grid)
            if D > 2:
                self.pair_tokens.tokens[:, 2:].normal_(std=0.02)
            self.head_logstd.bias.data.fill_(math.log(0.5))
            self.head_a.bias.data.zero_(); self.head_a.weight.data.zero_()

    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)
        S = self.state_enc(state)
        P = self.pair_tokens(state.size(0))
        H = self.cross(S, P)
        mu = self.head_mu(H)
        log_std = torch.clamp(self.head_logstd(H), -5.0, 2.0)
        a_logit = self.head_a(H).squeeze(-1) + self.alpha_offset
        return mu, log_std, a_logit


# ------------------------------------------------------------
# Critic / Buffer
# ------------------------------------------------------------
class QNet(nn.Module):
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
    def __init__(self, sdim, adim):
        super().__init__()
        self.q1, self.q2 = QNet(sdim, adim), QNet(sdim, adim)

    def forward(self, s, a):
        return self.q1(s, a), self.q2(s, a)

    def soft_update(self, tgt, tau):
        with torch.no_grad():
            for p, tp in zip(self.parameters(), tgt.parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size, device):
        self.device = device
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.obs2 = np.zeros((size, obs_dim), np.float32)
        self.acts = np.zeros((size, act_dim), np.float32)
        self.rews = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, s, a, r, s2, d):
        self.obs[self.ptr] = s; self.acts[self.ptr] = a; self.rews[self.ptr] = r
        self.obs2[self.ptr] = s2; self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, bs):
        idx = np.random.randint(0, self.size, size=bs)
        batch = dict(obs=self.obs[idx], obs2=self.obs2[idx], acts=self.acts[idx], rews=self.rews[idx], done=self.done[idx])
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


# ------------------------------------------------------------
# Trainer
# ------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.env = gym.make(cfg.env_name)
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])

        self.policy = SignedMixturePolicy(cfg).to(cfg.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic).to(cfg.device)
        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        # dirs
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        self.fig_dir = os.path.join(self.run_dir, "pdf")
        os.makedirs(self.fig_dir, exist_ok=True)

        # logs
        self.reward_log = []
        self.video_path = os.path.join(self.fig_dir, "dual_state_evolution.mp4")
        self.writer = imageio.get_writer(self.video_path, fps=cfg.video_fps)

        # 첫 프레임 저장
        self.save_dual_state_frame(0, include_tokens=True)

    # ---------------- RL loop ----------------
    def train(self):
        cfg = self.cfg
        obs, _ = self.env.reset(seed=cfg.seed)
        ep_ret, ep_len = 0.0, 0

        for step in range(1, cfg.max_steps + 1):
            # 행동 선택 (초기 탐험 후 간단 샘플)
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                mu, logstd, _ = self.policy.forward(s)  # [1,K,A]
                # 간단 버전: 첫 pair의 mean + noise 를 사용 (원하면 mixture-sampling로 교체 가능)
                a = mu[0, 0, :] + torch.randn_like(mu[0, 0, :]) * logstd[0, 0, :].exp()
                act = torch.tanh(a).detach().cpu().numpy()

            nobs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, nobs, float(done or trunc))
            obs = nobs; ep_ret += rew; ep_len += 1

            # ---- 핵심: reward 기반 로컬 shaping ----
            self._shaping_with_real_reward(act, rew)

            # critic 업데이트
            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self._update_critic(batch)

            # 시각화/비디오
            if step % cfg.eval_interval == 0:
                _ = self.save_dual_state_frame(step)
            if step % cfg.video_interval == 0:
                frame = self.save_dual_state_frame(step)
                self.writer.append_data(imageio.imread(frame))

            # 에피소드 종료
            if done or trunc:
                self.reward_log.append(ep_ret)
                print(f"[Episode] step={step}, return={ep_ret:.1f}, len={ep_len}")
                ep_ret, ep_len = 0.0, 0
                obs, _ = self.env.reset()

        self.writer.close()
        self.save_training_curve()
        print("✅ training finished.")

    # ---------------- Critic update ----------------
    def _update_critic(self, batch):
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]
        q1, q2 = self.critic(s, a)
        with torch.no_grad():
            # 심플 부트스트랩: 무작위 행동; 필요 시 policy.sample로 교체하고 entropy 항 추가 가능
            a2 = torch.tanh(torch.randn_like(a))
            tq1, tq2 = self.target(sn, a2)
            tmin = torch.min(tq1, tq2).squeeze(-1)
            y = r + self.cfg.gamma * (1 - d) * tmin
        loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True); loss.backward(); self.opt_critic.step()
        self.critic.soft_update(self.target, self.cfg.tau)

    # ---------------- Reward-driven shaping ----------------
    @torch.no_grad()
    def _shaping_with_real_reward(self, act_np, rew):
        """
        핵심 규칙:
          1) μ 이동: 보상 부호에 맞는 책임도 쪽(α 또는 1-α) + target(action) 근접 pair 위주
          2) σ 조정: |r| 클수록 축소, 작을수록 확대 (역시 해당 부호 + 근접 pair 위주)
          3) α 이동: 보상 부호에 따라 α ↑/↓ (가까울수록 크게)
        """
        cfg = self.cfg
        a2 = torch.tensor(act_np[:2], device=cfg.device, dtype=torch.float32)

        # 현재 pair 상태
        mu2 = self.policy.pair_tokens.tokens[:, :2]     # [K,2]
        sigma2 = self.policy.pair_sigma                 # [K,2]
        alpha = torch.sigmoid(self.policy.alpha_offset) # [K]

        # 가까움 가중치
        dist = torch.norm(a2.unsqueeze(0) - mu2, dim=1, keepdim=True)  # [K,1]
        w = torch.exp(-(dist**2) / cfg.tau_dist)                       # [K,1]

        # 보상 크기 스케일
        mag = float(min(abs(rew), 10.0))
        scale_r = (0.1 + 0.9 * math.tanh(mag / 5.0))   # 0.1 ~ 1.0

        # 부호별 책임도 가중치
        if rew >= 0:
            p_side = alpha.unsqueeze(-1)          # [K,1] (positive 책임도)
        else:
            p_side = (1.0 - alpha).unsqueeze(-1)  # [K,1] (negative 책임도)

        # ---------- μ 업데이트: action(target)으로 끌기 ----------
        dmu = cfg.beta_mu * w * p_side * (a2.unsqueeze(0) - mu2) * scale_r
        self.policy.pair_tokens.tokens.data[:, :2] += dmu

        # ---------- α 업데이트: 부호에 따라 강화/약화 ----------
        closeness = torch.exp(-torch.sum((mu2 - a2.unsqueeze(0))**2, dim=1) / 4.0)  # [K]
        dα = ((1.0 if rew >= 0 else -1.0) * closeness)
        dα = torch.clamp(dα * cfg.beta_alpha * (1.0 + math.log1p(mag)), -0.03, 0.03)
        self.policy.alpha_offset.data += dα
        self.policy.alpha_offset.data.clamp_(-3.0, 3.0)

        # 작은 보상 구간: α 중앙 수렴(탐색 유지)
        if abs(rew) < 1e-3:
            self.policy.alpha_offset.data.mul_(0.985)

        # ---------- σ 업데이트: |r| 클수록 축소, 작을수록 확대 ----------
        # s_mag ∈ [0,1], t ∈ [-1,1]  (t>0 → 축소, t<0 → 확대)
        s_mag = math.tanh(mag / 5.0)
        t = 2.0 * s_mag - 1.0
        sigma_delta = -cfg.var_rate * t * w * p_side * sigma2
        self.policy.pair_sigma.data += sigma_delta
        self.policy.pair_sigma.data.clamp_(0.08, 2.5)  # 붕괴/폭주 방지

    # ---------------- Visualization (pair_tokens 전용) ----------------
    @torch.no_grad()
    def save_dual_state_frame(self, step: int, include_tokens: bool=False):
        cfg = self.cfg
        K = cfg.k_pairs
        mu = self.policy.pair_tokens.tokens[:, :2].detach().cpu().numpy()   # [K,2]
        sigma = self.policy.pair_sigma.detach().cpu().numpy()               # [K,2]
        alpha = torch.sigmoid(self.policy.alpha_offset).detach().cpu().numpy()  # [K]

        # grid
        x = np.linspace(-6.5, 6.5, 260)
        y = np.linspace(-6.5, 6.5, 260)
        X, Y = np.meshgrid(x, y)
        Zp = np.zeros_like(X); Zn = np.zeros_like(X)

        for k in range(K):
            mx, my = mu[k]; sx, sy = max(0.1, float(sigma[k,0])), max(0.1, float(sigma[k,1]))
            G = np.exp(-((X-mx)**2/(2*sx**2) + (Y-my)**2/(2*sy**2))) / (2*np.pi*sx*sy)
            Zp += alpha[k] * G
            Zn += (1.0 - alpha[k]) * G

        if Zp.max() > 0: Zp /= Zp.max()
        if Zn.max() > 0: Zn /= Zn.max()

        fig = plt.figure()
        fig.set_size_inches(12.0, 6.8)  # 1920x1088 @ dpi=160
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y,  Zp, cmap='Reds',  alpha=0.65, linewidth=0, antialiased=True)
        ax.plot_surface(X, Y, -Zn, cmap='Blues', alpha=0.65, linewidth=0, antialiased=True)
        ax.scatter(mu[:,0], mu[:,1], np.zeros(K), c='k', marker='x', s=30)
        ax.set_title(f"Dual-State 3D Density — step {step}")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("density (+red/−blue)")
        ax.set_zlim(-1.0, 1.0)
        out = os.path.join(self.fig_dir, f"dual_state_{step:06d}.png")
        plt.savefig(out, dpi=160); plt.close()
        if include_tokens:
            print("📊 initial frame saved:", out)
        else:
            print(f"🧩 saved frame: step {step}")
        return out

    # ---------------- Reward curve ----------------
    def save_training_curve(self):
        rewards = np.array(self.reward_log, dtype=np.float32)
        if len(rewards) == 0:
            print("⚠️ No rewards logged — skipping curve plot"); return
        steps = np.arange(len(rewards))
        mean = rewards
        std = np.std(rewards)
        ci95 = 1.96 * std / max(1, np.sqrt(len(rewards)))
        plt.figure(figsize=(8,5))
        plt.plot(steps/1e6, mean, label=f"{self.cfg.env_name} (ours)", lw=2)
        plt.fill_between(steps/1e6, mean-ci95, mean+ci95, alpha=0.3)
        plt.title(f"{self.cfg.env_name} — Return vs Steps")
        plt.xlabel("Steps (×1e6)"); plt.ylabel("Return")
        plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
        out_path = os.path.join(self.run_dir, f"training_curve_{self.cfg.env_name}.png")
        os.makedirs(self.run_dir, exist_ok=True)
        plt.savefig(out_path, dpi=200); plt.close()
        print(f"📊 Saved training curve → {out_path}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    cfg = CFG()
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)
    tr = Trainer(cfg)
    tr.train()


if __name__ == "__main__":
    main()
