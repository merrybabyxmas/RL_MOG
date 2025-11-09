# ============================================================
# signed_mixture_sac_humanoid_v1.py
# ============================================================
# Headless 렌더링(EGL) 강제: 반드시 gymnasium/mujoco import 전에 설정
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
from mpl_toolkits.mplot3d import Axes3D

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


# ============================================================
# 🔧 Config
# ============================================================
@dataclass
class CFG:
    # ▶ 기본 환경: Humanoid-v4
    env_name: str = "Humanoid-v4"   # (Ant-v4 / HalfCheetah-v4 / Walker2d-v4 도 가능)
    # ▶ Humanoid에 맞춘 기본 하이퍼파라미터(안정성/학습속도 균형)
    batch_size: int = 512
    d_model: int = 512
    n_layers: int = 4
    n_dists: int = 16

    # ▶ obs/act dim은 아래에서 Env 생성 후 자동 갱신되지만,
    #   config.json 가독성을 위해 기본값도 Humanoid에 맞게 표기해둠
    obs_dim: int = 376
    act_dim: int = 17

    device: str = "cuda:1" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2
    target_entropy_scale: float = 1.0  # 일반 SAC: target_entropy = -act_dim * scale

    max_steps: int = 5_000_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    buffer_size: int = 1_000_000

    # ▶ 저장 경로
    save_dir: str = "./runs/signed_mix_sac_modern"
    pdf_dir: str =  "./runs/signed_mix_sac_modern"
    run_name: str = "Humanoid_v4_signedmix"
    seed: int = 42

    # ▶ 비디오 저장 옵션
    eval_episodes: int = 3
    video_fps: int = 30
    # 저장 용량 줄이고 싶으면 True: 반 해상도로 저장
    half_res_video: bool = False


# ============================================================
# 🧠 Attention Modules
# ============================================================
class AttentionLayer(nn.Module):
    def __init__(self, d_domain, d_model, n_heads=4):
        super().__init__()
        self.proj_in = nn.Linear(d_domain, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model)
        )
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, S, d_domain) 또는 (B, d_domain)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.proj_in(x)
        attn, _ = self.attn(h, h, h)
        h = self.norm1(h + attn)
        return self.norm2(h + self.ff(h))


class AttentionBlock(nn.Module):
    def __init__(self, n_layers, d_domain, d_model):
        super().__init__()
        self.first = AttentionLayer(d_domain, d_model)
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
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, S, A):
        # S: state tokens, A: action tokens
        h2, _ = self.attn(self.q(A), self.k(S), self.v(S))
        h = self.norm1(A + h2)
        return self.norm2(h + self.ff(h))


# ============================================================
# 🎯 Policy Network (Signed Mixture of Gaussians)
# ============================================================
class ActionEmbeddings(nn.Module):
    def __init__(self, n_dist, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(n_dist, d_model) * 0.02)

    def forward(self, B):
        # (B, n_dist, d_model)
        return self.tokens.unsqueeze(0).expand(B, -1, -1)


class ActionProj(nn.Module):
    def __init__(self, d_model, out_dim):
        super().__init__()
        self.proj = nn.Linear(d_model, out_dim)

    def forward(self, x):
        return self.proj(x)  # (B, n_dist, out_dim)


class PolicyNetwork(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.k = cfg.n_dists // 2  # +k / -k
        self.state_attn = AttentionBlock(cfg.n_layers, cfg.obs_dim, cfg.d_model)
        self.action_tokens = ActionEmbeddings(cfg.n_dists, cfg.d_model)
        self.action_attn = AttentionBlock(cfg.n_layers, cfg.d_model, cfg.d_model)
        self.cross = CrossAttentionBlock(cfg.d_model)
        # per token → [mu (A), log_std (A), weight (1)] = 2*A + 1
        self.head = ActionProj(cfg.d_model, 2 * cfg.act_dim + 1)

    def forward(self, state):
        if state.dim() == 2:
            state = state.unsqueeze(1)  # (B,1,obs)
        S = self.state_attn(state)  # (B,1,d_model)
        A = self.action_attn(self.action_tokens(state.size(0)))  # (B,n_dist,d_model)
        A_ = self.cross(S, A)  # (B,n_dist,d_model)
        return self.head(A_)    # (B,n_dist, 2*A+1)

    def split_params(self, params):
        A = self.cfg.act_dim
        mu = params[..., :A]
        log_std = torch.clamp(params[..., A:2*A], -5, 2)
        w = params[..., 2*A]  # (B,n_dist)
        return mu, log_std, w

    def normalized_weights(self, w):
        # w: (B, n_dist) → α (positive side), β (negative side)
        k = self.k
        α_raw, β_raw = w[:, :k], w[:, k:]
        α = F.softplus(α_raw)         # >= 0
        β = -F.softplus(β_raw)        # <= 0
        total = α.sum(-1, keepdim=True) + β.abs().sum(-1, keepdim=True) + 1e-12
        α, β = α/total, β/total
        return α, β  # (B,k), (B,k) (β는 음수)

    def gaussian_pdf(self, x, mu, log_std):
        # x: (B,A) or (B,1,A)
        # mu/log_std: (B,n_dist,A)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B,1,A)
        var = torch.exp(2*log_std)
        norm = 1.0 / torch.sqrt(2*math.pi*var)
        # (B,n_dist,A) → product over A
        return (norm * torch.exp(-0.5*(x - mu)**2 / var)).prod(-1)  # (B,n_dist)

    def sample_action(self, state, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            a: (B, A)
            log_pi: (B,)
        """
        params = self.forward(state)
        mu, log_std, w = self.split_params(params)
        B, n_dist, A = mu.shape
        k = self.k

        mu_p, log_std_p = mu[:, :k, :], log_std[:, :k, :]
        mu_n, log_std_n = mu[:, k:, :], log_std[:, k:, :]

        α, β = self.normalized_weights(w)             # (B,k), (B,k)
        prob = torch.cat([α, β.abs()], dim=-1)        # (B, n_dist)
        prob = prob / prob.sum(-1, keepdim=True)

        mu_all = torch.cat([mu_p, mu_n], dim=1)       # (B,n_dist,A)
        log_std_all = torch.cat([log_std_p, log_std_n], dim=1)

        if deterministic:
            idx = torch.argmax(prob, dim=-1)          # (B,)
            a = mu_all[torch.arange(B, device=mu.device), idx, :]
            log_pi = torch.zeros(B, device=mu.device)
            return a, log_pi

        # Gumbel-TopK for mixture index
        g = -torch.log(-torch.log(torch.rand_like(prob) + 1e-8) + 1e-8)
        logits = torch.log(prob + 1e-8) + g
        onehot = F.one_hot(torch.argmax(logits, dim=-1), num_classes=prob.size(-1)).float()  # (B,n_dist)

        eps = torch.randn(B, n_dist, A, device=mu.device)
        samples = mu_all + torch.exp(log_std_all) * eps
        a = torch.einsum("bk,bka->ba", onehot, samples)  # (B,A)

        # log mixture pdf
        pdfs = self.gaussian_pdf(a, mu_all, log_std_all)  # (B,n_dist)
        mix_pdf = torch.sum(prob * pdfs, dim=-1) + 1e-12  # (B,)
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
        # 학습 env는 빠른 step을 위해 기본 모드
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
            f"save_dir: {self.run_dir}",
            f"start_steps/update_after/update_every: {cfg.start_steps} / {cfg.update_after} / {cfg.update_every}",
            f"batch_size: {cfg.batch_size}, d_model: {cfg.d_model}, n_layers: {cfg.n_layers}, n_dists: {cfg.n_dists}",
            f"lrs: actor={cfg.lr_actor}, critic={cfg.lr_critic}, alpha={cfg.lr_alpha}",
            f"gamma={cfg.gamma}, tau={cfg.tau}, temp_init={cfg.temperature_init}, target_entropy_scale={cfg.target_entropy_scale}",
        ]
        print("\n".join(["🚀 Trainer initialized"] + info_lines))
        with open(os.path.join(self.run_dir, "info.txt"), "w") as f:
            f.write("\n".join(info_lines) + "\n")

        self.train_log, self.eval_log = [], []
        self.best_eval = -float("inf")
        
                
        os.makedirs(os.path.join(self.run_dir, "pdf"), exist_ok=True)
        self.pdf_dir = os.path.join(self.run_dir, "pdf")
        self.pdf_stats = []

    @torch.no_grad()
    def visualize_pdf(self, step: int):
        """
        현재 policy의 mixture 분포(α, β, μ, σ)를 기반으로
        Signed Gaussian Mixture를 2D, 3D로 시각화하고 pdf_stats_log.json에 기록.
        """
        cfg = self.cfg
        pdf_dir = self.pdf_dir
        os.makedirs(pdf_dir, exist_ok=True)

        # 샘플 dummy state (평균 시각화용)
        dummy_state = torch.zeros((1, cfg.obs_dim), device=cfg.device)
        params = self.policy.forward(dummy_state)  # (1, n_dist, 2A+1)
        mu, log_std, w = self.policy.split_params(params)
        mu, log_std, w = mu[0].cpu(), log_std[0].cpu(), w[0].cpu()

        α, β = self.policy.normalized_weights(w.unsqueeze(0))
        α, β = α[0].cpu().numpy(), β[0].cpu().numpy()

        # 평균/분산/weight 정보 저장용
        mu_np = mu.numpy()
        std_np = np.exp(log_std.numpy())
        weights = np.concatenate([α, β], axis=0)

        pdf_stats = {
            "step": step,
            "mu_mean": mu_np.mean(axis=-1).tolist(),
            "mu_std": mu_np.std(axis=-1).tolist(),
            "log_std_mean": log_std.numpy().mean(axis=-1).tolist(),
            "weights": weights.tolist(),
            "alpha_sum": float(α.sum()),
            "beta_sum": float(β.sum()),
        }
        self.pdf_stats.append(pdf_stats)

        with open(os.path.join(pdf_dir, "pdf_stats_log.json"), "w") as f:
            json.dump(self.pdf_stats[-200:], f, indent=2)
        # ============ 2D Signed PDF (mu[0,1] 기준) ============
        plt.figure(figsize=(6, 5))
        x = np.linspace(-2, 2, 300)
        y = np.linspace(-2, 2, 300)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        # α는 +, β는 -인 signed mixture
        weights = np.concatenate([α, β], axis=0)

        # 각 mixture component의 PDF 합산 (signed)
        for i in range(cfg.n_dists):
            mx, my = mu_np[i, 0], mu_np[i, 1]
            sx, sy = std_np[i, 0], std_np[i, 1]
            w_i = weights[i]  # ✅ sign 유지
            pdf_i = w_i * np.exp(-((X - mx)**2 / (2*sx**2) + (Y - my)**2 / (2*sy**2))) / (2*np.pi*sx*sy)
            Z += pdf_i

        # signed contour plot
        plt.contourf(X, Y, Z, levels=60, cmap="coolwarm",
                    vmin=-np.max(np.abs(Z)), vmax=np.max(np.abs(Z)))
        plt.colorbar(label="Signed Density (+α / -β)")
        plt.title(f"Signed GMM PDF (step {step})")
        plt.xlabel("dim[0]")
        plt.ylabel("dim[1]")
        plt.tight_layout()
        plt.savefig(os.path.join(pdf_dir, f"pdf_{step}.png"))
        plt.close()

        # ============ 3D Signed PDF ============
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, Z, cmap="coolwarm", linewidth=0, antialiased=True)
        ax.set_zlim(-np.max(np.abs(Z)), np.max(np.abs(Z)))  # symmetrical z-axis
        ax.set_title(f"Signed GMM PDF 3D (step {step})")
        ax.set_xlabel("dim[0]")
        ax.set_ylabel("dim[1]")
        ax.set_zlabel("Signed Density")
        plt.tight_layout()
        plt.savefig(os.path.join(pdf_dir, f"pdf3d_{step}.png"))
        plt.close()
        print(f"📈 Saved signed PDF visualization → {pdf_dir}/pdf_{step}.png , pdf3d_{step}.png")

    def plot_train_rewards(self):
        """Episode별 reward 변화를 선 그래프로 저장"""
        rewards = [log["reward"] for log in self.train_log if "reward" in log]
        if len(rewards) < 5:
            return  # 데이터 너무 적으면 skip

        plt.figure(figsize=(7, 5))
        plt.plot(rewards, label="Episode Reward", color="steelblue")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Training Reward over Episodes")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "train_rewards.png"))
        plt.close()

    def plot_eval_returns(self):
        """평가 시점별 평균 return 변화를 선 그래프로 저장"""
        if len(self.eval_log) == 0:
            return
        steps = [e["step"] for e in self.eval_log]
        returns = [e["avg_return"] for e in self.eval_log]
        stds = [e["std_return"] for e in self.eval_log]

        plt.figure(figsize=(7, 5))
        plt.plot(steps, returns, color="darkorange", label="Eval avg return")
        plt.fill_between(steps,
                         np.array(returns) - np.array(stds),
                         np.array(returns) + np.array(stds),
                         color="orange", alpha=0.2)
        plt.xlabel("Step")
        plt.ylabel("Avg Return")
        plt.title("Evaluation Return over Steps")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "eval_returns.png"))
        plt.close()

    @torch.no_grad()
    def evaluate(self, episodes=None, record_video=True, step=None):
        cfg = self.cfg
        if episodes is None:
            episodes = cfg.eval_episodes

        returns = []
        video_dir = os.path.join(self.run_dir, "videos")

        for ep in range(episodes):
            # 평가용 env: headless rgb_array
            eval_env = gym.make(cfg.env_name, render_mode="rgb_array" if record_video else None)
            obs, info = eval_env.reset(seed=cfg.seed)
            done, trunc, total_r = False, False, 0.0
            frames = []

            while not (done or trunc):
                obs_t = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                act, _ = self.policy.sample_action(obs_t, deterministic=True)
                act = act.detach().cpu().numpy()[0]
                obs, r, done, trunc, _ = eval_env.step(act)
                total_r += r

                if record_video:
                    frame = eval_env.render()  # (H, W, 3) uint8
                    if cfg.half_res_video:
                        frame = frame[::2, ::2]  # downscale by 2
                    frames.append(frame)

            returns.append(total_r)

            if record_video and step is not None:
                video_path = os.path.join(video_dir, f"eval_step_{step}_ep{ep}.mp4")
                imageio.mimsave(video_path, frames, fps=cfg.video_fps)
                print(f"🎥 Saved video: {video_path}")

            eval_env.close()

        avg_r, std_r = float(np.mean(returns)), float(np.std(returns))
        print(f"[EVAL] step={step if step is not None else -1} avg={avg_r:.1f} ± {std_r:.1f}")
        self.eval_log.append({"step": step if step is not None else -1, "avg_return": avg_r, "std_return": std_r})
        with open(os.path.join(self.run_dir, "eval_log.json"), "w") as f:
            json.dump(self.eval_log, f, indent=2)

        # best model 저장
        if avg_r > self.best_eval:
            self.best_eval = avg_r
            torch.save(self.policy.state_dict(), os.path.join(self.run_dir, "best_policy.pt"))
            print(f"💾 Saved new best model (avg={avg_r:.2f})")
        print(f"[EVAL] episode {ep} frames={len(frames)} steps={len(frames)} return={total_r:.2f}")
        self.visualize_pdf(step)
        self.plot_train_rewards()
        self.plot_eval_returns()
        return avg_r

    def update(self, batch):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # ----- Critic update -----
        q1, q2 = self.critic(s, a)
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn)
            tq1, tq2 = self.target(sn, a2)
            tq = torch.min(tq1, tq2).squeeze(-1)
            alpha = self.log_alpha.exp().clamp(1e-6, 100)
            y = r + cfg.gamma * (1.0 - d) * (tq - alpha * logp2)
        q_loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True)
        q_loss.backward()
        self.opt_critic.step()

        # ----- Actor update -----
        a_pi, log_pi = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha * log_pi - q_pi).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.opt_actor.step()

        # ----- Alpha(temperature) update -----
        target_entropy = -cfg.act_dim * cfg.target_entropy_scale
        
        
        alpha = self.log_alpha.exp()
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()        
                
        
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        # ----- Soft update -----
        self.critic.soft_update(self.target, cfg.tau)

        # ----- Step-wise train log (간단 요약) -----
        self.train_log.append({
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": float(alpha.item()),
            "log_pi": float(log_pi.mean().item())
        })
        # 매 업데이트마다 덮어쓰기(실시간 반영)
        with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
            json.dump(self.train_log[-1000:], f, indent=2)  # 파일 사이즈 방지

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
                    act, _ = self.policy.sample_action(obs_t)
                    act = act.detach().cpu().numpy()[0]

            next_obs, rew, done, trunc, info = self.env.step(act)
            self.buffer.store(obs, act, rew, next_obs, float(done or trunc))
            obs = next_obs
            episode_reward += rew

            if done or trunc:
                print(f"[Episode] reward={episode_reward:.1f}")
                self.train_log.append({"step": step, "reward": float(episode_reward)})
                with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
                    json.dump(self.train_log[-1000:], f, indent=2)
                obs, info = self.env.reset()
                episode_reward = 0.0



            # ----- Update -----
            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self.update(batch)

                # # 체크포인트(최근 policy/critic 저장)
                # torch.save(self.policy.state_dict(), os.path.join(self.run_dir, "ckpts", f"policy_step_{step}.pt"))
                # torch.save(self.critic.state_dict(), os.path.join(self.run_dir, "ckpts", f"critic_step_{step}.pt"))

            # ----- Evaluate & Record Video -----
            if step % cfg.eval_interval == 0:
                self.evaluate(episodes=cfg.eval_episodes, record_video=True, step=step)


# ============================================================
# 🚀 Main
# ============================================================
def main():
    cfg = CFG()  # 기본은 Humanoid-v4. 다른 환경으로 바꾸려면 env_name만 수정하세요.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
