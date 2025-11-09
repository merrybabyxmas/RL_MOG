# ============================================================
# train_shared_signedmix_humanoid.py
#   - Shared-μ Signed GMM SAC (No w_k): pair sampling uses only a_k
#   - a_k: positive prob, (1-a_k): negative prob (both exist at same μ)
#   - Reward-polarity shaping: near-responsible pair → μ pull & a push
#   - Visualization: pos / neg / overlap (μ-shared, overlapping densities)
# ============================================================
import os
os.environ["MUJOCO_GL"] = "egl"

import math, time, json, copy, random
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
    env_name: str = "Humanoid-v4"
    batch_size: int = 512

    d_model: int = 512
    n_layers: int = 4
    k_pairs: int = 8              # total components = k (μ/logσ shared). pos/neg co-exist at same μ

    # obs/act dims will be updated after env construction
    obs_dim: int = 376
    act_dim: int = 17

    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005

    # SAC entropy target scale
    temperature_init: float = 0.2
    target_entropy_scale: float = 1.0  # target = -act_dim * scale

    # shaping coefficients
    lambda_ab: float = 1.0       # a/b polarity (BCE)
    lambda_mu: float = 0.25      # μ attraction
    resp_temp: float = 1.0       # responsibility softmax temperature
    rew_scale: float = 0.01      # |r| scaling for shaping stability

    max_steps: int = 5_000_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    buffer_size: int = 1_000_000
    eval_episodes: int = 3
    video_fps: int = 30
    half_res_video: bool = False

    # Save
    save_dir: str = "./runs/signed_mix_sac_v6_no_w"
    run_name: str = "Humanoid_signed_mix_sac_v6_no_w"
    seed: int = 42


# ============================================================
# 🧠 Tiny Attention Blocks (상태/액션 토큰 인코딩)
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
        # S: (B,1,D), A: (B,K,D)
        q, k, v = self.q(A), self.k(S), self.v(S)
        out, _ = self.attn(q, k, v)
        h = self.n1(A + out)
        return self.n2(h + self.ff(h))


# ============================================================
# 🎯 Shared-μ Signed Mixture Policy (No w_k)
#   - k pairs share μ/logσ; pos/neg exist at same μ
#   - a_k in (0,1) via sigmoid → (1-a_k) is negative prob
#   - Pair sampling uses only a_k (normalized)
# ============================================================
class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model) * 0.02)

    def forward(self, B):
        return self.tokens.unsqueeze(0).expand(B, -1, -1)  # (B,K,D)


class SharedMixturePolicy(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A, D = cfg.k_pairs, cfg.act_dim, cfg.d_model

        # encoders
        self.state_enc = AttentionBlock(cfg.n_layers, cfg.obs_dim, D)
        self.pair_tokens = ActionEmbeddings(K, D)
        self.cross = CrossAttentionBlock(D)

        # heads
        self.head_mu = nn.Linear(D, A)            # shared μ_k
        self.head_logstd = nn.Linear(D, A)        # shared logσ_k
        self.head_a = nn.Linear(D, 1)             # sign weight a_k (sigmoid)

        self._init_heads_spread()

    def _init_heads_spread(self):
        """
        Initialize μ spread uniformly; σ wide; α=0.5 (perfect symmetry)
        """
        with torch.no_grad():
            K, A, D = self.cfg.k_pairs, self.cfg.act_dim, self.cfg.d_model

            # μ spread evenly from -1 to 1 in dim0 (others 0)
            grid = torch.linspace(-1.0, 1.0, steps=K)
            mu_bias = torch.zeros(K, A)
            mu_bias[:, 0] = grid
            self.pair_tokens.tokens.data.copy_(F.pad(mu_bias, (0, D - mu_bias.shape[1])))

            # wide std (≈0.8)
            # We can't set head_logstd bias per-pair directly here (head acts on H),
            # but bias=log(0.8) will push initial std toward 0.8.
            self.head_logstd.bias.data.fill_(math.log(0.8))
            self.head_logstd.weight.data.zero_()

            # a = 0.5 (sigmoid(0))
            self.head_a.bias.data.zero_()
            self.head_a.weight.data.zero_()

    # ----- forward -----
    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)  # (B,1,obs)
        B = state.size(0)
        S = self.state_enc(state)                  # (B,1,D)
        P = self.pair_tokens(B)                    # (B,K,D)
        H = self.cross(S, P)                       # (B,K,D)

        mu = self.head_mu(H)                       # (B,K,A)
        log_std = torch.clamp(self.head_logstd(H), -5.0, 2.0)  # (B,K,A)
        a_logit = self.head_a(H).squeeze(-1)       # (B,K)

        return mu, log_std, a_logit

    # ----- helper -----
    @staticmethod
    def gaussian_pdf(x, mu, log_std):
        # x: (B,A) or (B,1,A)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B,1,A)
        var = torch.exp(2.0 * log_std)
        norm = 1.0 / torch.sqrt(2.0 * math.pi * var)
        return (norm * torch.exp(-0.5 * (x - mu) ** 2 / var)).prod(-1)  # (B,K)

    def responsibilities(self, x, mu, log_std, temp=1.0):
        """
        r_k ∝ N(x | μ_k, σ_k)  (soft responsibility, independent of a)
        """
        pdf = self.gaussian_pdf(x, mu, log_std)  # (B,K)
        z = F.softmax(torch.log(pdf + 1e-12) / max(temp, 1e-6), dim=-1)
        return z  # (B,K)

    # ----- action sampling (pair ~ normalized a_k) -----
    def sample_action(self, state, deterministic=False):
        """
        Pair sampling uses only a_k:
           p(pair=k) = a_k / sum_j a_j   (ε-smoothing)
        Sign is sampled as s ~ Bernoulli(a_k) (tag only; μ shared for pos/neg)
        Action ~ N(μ_k, σ_k)  (sign does not shift μ; pos/neg co-exist at same μ)
        """
        mu, log_std, a_logit = self.forward(state)
        a = torch.sigmoid(a_logit)                         # (B,K)
        B, K, A = mu.shape

        # pair categorical probs from a (with small epsilon)
        probs = a + 1e-6
        probs = probs / probs.sum(-1, keepdim=True)        # (B,K)

        if deterministic:
            idx = torch.argmax(probs, dim=-1)              # (B,)
            sel_mu = mu[torch.arange(B), idx, :]
            action = sel_mu                                 # deterministic: mean
            # mixture pdf for log_pi using a-only mixture
            pdf_all = self.gaussian_pdf(action, mu, log_std)     # (B,K)
            mix = (probs * pdf_all).sum(-1) + 1e-12
            log_pi = torch.log(mix)
            return action, log_pi

        # stochastic: sample pair via categorical
        # (Gumbel-trick for differentiable argmax-free sampling)
        g = -torch.log(-torch.log(torch.rand_like(probs) + 1e-8) + 1e-8)
        idx = torch.argmax(torch.log(probs + 1e-8) + g, dim=-1)  # (B,)

        # sample sign (tag only)
        a_sel = a[torch.arange(B), idx]
        sign = torch.bernoulli(a_sel).float()                      # 1(pos)/0(neg), tag only

        # reparameterized Gaussian sample from selected pair
        eps = torch.randn(B, A, device=mu.device)
        sel_mu = mu[torch.arange(B), idx, :]
        sel_std = torch.exp(log_std[torch.arange(B), idx, :])
        action = sel_mu + sel_std * eps

        # mixture log_pi with a-only mixture
        pdf_all = self.gaussian_pdf(action, mu, log_std)          # (B,K)
        mix = (probs * pdf_all).sum(-1) + 1e-12
        log_pi = torch.log(mix)
        return action, log_pi

    # ----- shaping losses (reward polarity) -----
    def shaping_losses(self, s, a_taken, r, mu, log_std, a_logit, cfg: CFG):
        """
        s: states (B,obs)
        a_taken: actions from buffer (B,A)
        r: rewards (B,)  → sign target: pos(1)/neg(0)
        returns: (loss_ab, loss_mu)
        """
        with torch.no_grad():
            resp = self.responsibilities(a_taken, mu, log_std, temp=cfg.resp_temp)  # (B,K)
            pos_mask = (r > 0).float().unsqueeze(-1)  # (B,1)
            # weight factor by |reward|
            mag = (r.abs() * cfg.rew_scale).unsqueeze(-1).clamp_(max=1.0)  # (B,1)

        # a/b polarity: a should be 1 for pos, 0 for neg (per responsible pairs)
        a_prob = torch.sigmoid(a_logit)                           # (B,K)
        a_tgt = pos_mask.expand_as(a_prob)
        # responsibility & |r|-weighted BCE
        loss_ab = F.binary_cross_entropy(a_prob, a_tgt, weight=(resp * (0.5 + mag)))
        loss_ab = cfg.lambda_ab * loss_ab

        # μ attraction: pull μ_k toward action when that sample is responsible
        mu_diff = (mu - a_taken.unsqueeze(1))                     # (B,K,A)
        loss_mu = (resp.unsqueeze(-1) * (mu_diff ** 2)).mean() * cfg.lambda_mu

        return loss_ab, loss_mu


# ============================================================
# 🧮 Critic (Double Q)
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
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.obs2 = np.zeros((size, obs_dim), np.float32)
        self.acts = np.zeros((size, act_dim), np.float32)
        self.rews = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, s, a, r, s2, d):
        self.obs[self.ptr] = s
        self.acts[self.ptr] = a
        self.rews[self.ptr] = r
        self.obs2[self.ptr] = s2
        self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        batch = dict(
            obs=self.obs[idx],
            obs2=self.obs2[idx],
            acts=self.acts[idx],
            rews=self.rews[idx],
            done=self.done[idx],
        )
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


# ============================================================
# 🧩 Trainer
# ============================================================
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg

        # Env
        self.env = gym.make(cfg.env_name)
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])

        # Models
        self.policy = SharedMixturePolicy(cfg).to(cfg.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic).to(cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), device=cfg.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        # Save
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "videos"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "ckpts"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "pdf"), exist_ok=True)

        self.pdf_dir = os.path.join(self.run_dir, "pdf")
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        self.train_log, self.eval_log = [], []
        self.best_eval = -1e18
        self.pdf_stats = []

        print("🚀 Trainer initialized")
        print(f"env={cfg.env_name}, device={cfg.device}, obs={cfg.obs_dim}, act={cfg.act_dim}")
        print(f"k_pairs={cfg.k_pairs}, d_model={cfg.d_model}, n_layers={cfg.n_layers}")

    @torch.no_grad()
    def visualize_pdf(self, step: int):
        """
        Overlapping shared-μ view:
          Z_pos = Σ_k α_k N(x|μ_k,σ_k)
          Z_neg = Σ_k (1-α_k) N(x|μ_k,σ_k)
          Z_ovl = Z_pos - Z_neg
        """
        cfg = self.cfg
        pdf_dir = self.pdf_dir
        os.makedirs(pdf_dir, exist_ok=True)

        dummy = torch.zeros((1, cfg.obs_dim), device=cfg.device)
        mu, log_std, a_logit = self.policy.forward(dummy)
        a = torch.sigmoid(a_logit)[0].cpu().numpy()     # (K,)
        mu = mu[0].cpu().numpy()                        # (K,A)
        log_std = log_std[0].cpu().numpy()              # (K,A)
        K = cfg.k_pairs

        x = np.linspace(-2, 2, 250)
        y = np.linspace(-2, 2, 250)
        X, Y = np.meshgrid(x, y)
        Z_pos, Z_neg = np.zeros_like(X), np.zeros_like(X)

        for k in range(K):
            mx, my = mu[k, 0], mu[k, 1] if cfg.act_dim > 1 else 0.0
            sx, sy = math.exp(log_std[k, 0]), math.exp(log_std[k, 1] if cfg.act_dim > 1 else log_std[k, 0])
            pdf = np.exp(-((X - mx)**2/(2*sx**2) + (Y - my)**2/(2*sy**2))) / (2*np.pi*sx*sy)
            Z_pos += a[k] * pdf
            Z_neg += (1.0 - a[k]) * pdf

        vmax = max(Z_pos.max(), Z_neg.max())

        # Positive
        plt.figure(figsize=(6,5))
        plt.contourf(X, Y, Z_pos, levels=60, cmap="Reds", vmin=0, vmax=vmax)
        plt.colorbar(label="Positive density (Σ α_k N)")
        plt.title(f"Positive Density (step {step})")
        plt.tight_layout()
        plt.savefig(os.path.join(pdf_dir, f"pdf_pos_{step}.png"))
        plt.close()

        # Negative
        plt.figure(figsize=(6,5))
        plt.contourf(X, Y, -Z_neg, levels=60, cmap="Blues_r", vmin=-vmax, vmax=0)
        plt.colorbar(label="Negative density (−Σ (1−α_k) N)")
        plt.title(f"Negative Density (step {step})")
        plt.tight_layout()
        plt.savefig(os.path.join(pdf_dir, f"pdf_neg_{step}.png"))
        plt.close()

        # Overlap (signed)
        plt.figure(figsize=(6,5))
        plt.contourf(X, Y, Z_pos - Z_neg, levels=60, cmap="coolwarm",
                     vmin=-(Z_pos - Z_neg).max(), vmax=(Z_pos - Z_neg).max())
        plt.colorbar(label="Overlap (Σ α N − Σ (1−α) N)")
        plt.title(f"Overlapping Signed Mixture (step {step})")
        plt.tight_layout()
        plt.savefig(os.path.join(pdf_dir, f"pdf_overlap_{step}.png"))
        plt.close()

        self.pdf_stats.append({
            "step": step,
            "a_mean": float(np.mean(a)),
            "a_std": float(np.std(a))
        })
        with open(os.path.join(pdf_dir, "pdf_stats_log.json"), "w") as f:
            json.dump(self.pdf_stats[-200:], f, indent=2)

        print(f"📈 Saved pos/neg/overlap density → step {step}")

    # ---------- Evaluate ----------
    @torch.no_grad()
    def evaluate(self, episodes=None, record_video=True, step=None):
        cfg = self.cfg
        if episodes is None:
            episodes = cfg.eval_episodes
        returns = []
        for ep in range(episodes):
            env = gym.make(cfg.env_name, render_mode="rgb_array" if record_video else None)
            obs, _ = env.reset(seed=cfg.seed)
            done = False; trunc = False; total_r = 0.0
            frames = []
            while not (done or trunc):
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                act, _ = self.policy.sample_action(s, deterministic=True)
                act = act.detach().cpu().numpy()[0]
                obs, r, done, trunc, _ = env.step(act)
                total_r += r
                if record_video:
                    frame = env.render()
                    if cfg.half_res_video: frame = frame[::2, ::2]
                    frames.append(frame)
            returns.append(total_r)
            if record_video and step is not None:
                path = os.path.join(self.run_dir, "videos", f"eval_step_{step}_ep{ep}.mp4")
                imageio.mimsave(path, frames, fps=cfg.video_fps)
                print(f"🎥 Saved {path}")
            env.close()

        avg, std = float(np.mean(returns)), float(np.std(returns))
        self.eval_log.append({"step": step if step else -1, "avg_return": avg, "std_return": std})
        with open(os.path.join(self.run_dir, "eval_log.json"), "w") as f:
            json.dump(self.eval_log, f, indent=2)
        print(f"[EVAL] step={step} avg={avg:.1f} ± {std:.1f}")

        if avg > self.best_eval:
            self.best_eval = avg
            torch.save(self.policy.state_dict(), os.path.join(self.run_dir, "best_policy.pt"))
            print(f"💾 Saved new best policy (avg={avg:.2f})")

        self.visualize_pdf(step if step else 0)
        self.plot_train_rewards()
        self.plot_eval_returns()
        return avg

    # ------------------------------------------------------------
    def plot_train_rewards(self):
        rewards = [log["episode_return"] for log in self.train_log if "episode_return" in log]
        if len(rewards) < 5: return
        plt.figure(figsize=(7, 5))
        plt.plot(rewards, label="Episode Return", color="steelblue")
        plt.xlabel("Episode"); plt.ylabel("Return"); plt.title("Training Return over Episodes")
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

    # ---------- Update ----------
    def update(self, batch):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # critic
        q1, q2 = self.critic(s, a)
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn)
            tq1, tq2 = self.target(sn, a2)
            tq = torch.min(tq1, tq2).squeeze(-1)
            alpha = self.log_alpha.exp().clamp(1e-6, 100)
            y = r + cfg.gamma * (1.0 - d) * (tq - alpha * logp2)
        q_loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True); q_loss.backward(); self.opt_critic.step()

        # actor (SAC) + shaping
        a_pi, log_pi = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha * log_pi - q_pi).mean()

        # shaping terms with buffer action a (as supervised signal)
        mu, log_std, a_logit = self.policy.forward(s)
        loss_ab, loss_mu = self.policy.shaping_losses(
            s, a, r, mu, log_std, a_logit, cfg
        )
        total_actor = policy_loss + loss_ab + loss_mu
        self.opt_actor.zero_grad(set_to_none=True); total_actor.backward(); self.opt_actor.step()

        # temperature
        target_entropy = -cfg.act_dim * cfg.target_entropy_scale
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True); alpha_loss.backward(); self.opt_alpha.step()

        # soft update
        self.critic.soft_update(self.target, cfg.tau)

        # log
        self.train_log.append({
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha_temp": float(alpha.item()),
            "log_pi": float(log_pi.mean().item()),
            "loss_ab": float(loss_ab.item()),
            "loss_mu": float(loss_mu.item()),
        })

    # ---------- Train Loop ----------
    def train(self):
        cfg = self.cfg
        obs, _ = self.env.reset(seed=cfg.seed)
        ep_ret = 0.0

        for step in range(1, cfg.max_steps + 1):
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                with torch.no_grad():
                    s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                    act, _ = self.policy.sample_action(s)
                    act = act[0].cpu().numpy()

            next_obs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, next_obs, float(done or trunc))
            obs = next_obs
            ep_ret += rew

            if done or trunc:
                print(f"[Episode] return={ep_ret:.1f}")
                self.train_log.append({"episode_return": float(ep_ret)})
                with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
                    json.dump(self.train_log[-1000:], f, indent=2)
                obs, _ = self.env.reset()
                ep_ret = 0.0

            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self.update(batch)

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

    os.makedirs(os.path.join(cfg.save_dir, cfg.run_name), exist_ok=True)
    with open(os.path.join(cfg.save_dir, cfg.run_name, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
