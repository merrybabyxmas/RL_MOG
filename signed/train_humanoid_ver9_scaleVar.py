# ============================================================
# 📦 Signed-GMM SAC (Live CSV + Smoothed Plot + Per-GPU 3 runs)
# ============================================================
import os, math, json, copy, random, time, csv, datetime
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import imageio
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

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
    obs_dim: int = 376
    act_dim: int = 17
    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2
    buffer_size: int = 1_000_000
    max_steps: int = 1_500_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    video_interval: int = 10_000
    video_fps: int = 8

    # reward-driven shaping (abs-scale sigma)
    beta_mu: float = 0.001
    beta_alpha: float = 0.01
    tau_dist: float = 8.0
    var_rate: float = 0.12
    sigma_min: float = 0.05
    sigma_max: float = 3.0
    eps_scale_r: float = 0.1

    # smoothing & plotting
    smooth_N: int = 20          # 최근 N 에피소드 이동평균
    plot_interval: int = 10_000 # step 간격으로 plot 갱신

    # scaling anchors
    best_return: dict = None
    worst_return: dict = None

    # paths & seed
    save_dir: str = "./runs/signed_gmm_sac_v9"
    run_name: str = "Humanoid_SignedGMM_SAC_v9"
    seed: int = 42

    def __post_init__(self):
        if self.best_return is None:
            self.best_return = {
                "Hopper-v4":      3800.0,
                "HalfCheetah-v4": 12000.0,
                "Walker2d-v4":    5200.0,
                "Ant-v4":         7000.0,
                "Humanoid-v4":    10000.0,
            }
        if self.worst_return is None:
            self.worst_return = {
                "Hopper-v4":      2000.0,
                "HalfCheetah-v4": 6000.0,
                "Walker2d-v4":    3000.0,
                "Ant-v4":         3500.0,
                "Humanoid-v4":    5000.0,
            }

# ------------------------------------------------------------
# Tiny-attention trunk
# ------------------------------------------------------------
class AttentionLayer(nn.Module):
    def __init__(self, d_in, d_model, n_heads=4):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
    def forward(self, x):
        if x.dim()==2: x=x.unsqueeze(1)
        h = self.proj(x)
        a,_ = self.attn(h,h,h)
        h = self.n1(h+a)
        return self.n2(h+self.ff(h))

class AttentionBlock(nn.Module):
    def __init__(self, n_layers, d_in, d_model):
        super().__init__()
        self.first = AttentionLayer(d_in, d_model)
        self.mains = nn.ModuleList([AttentionLayer(d_model, d_model) for _ in range(n_layers-1)])
    def forward(self, x):
        h = self.first(x)
        for m in self.mains: h=m(h)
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
        out,_ = self.attn(q,k,v)
        h = self.n1(A+out)
        return self.n2(h+self.ff(h))

# ------------------------------------------------------------
# Policy: Signed Mixture
# ------------------------------------------------------------
class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model)*0.02)
    def forward(self, B):  # [B,K,D]
        return self.tokens.unsqueeze(0).expand(B, -1, -1)

class SignedMixturePolicy(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A, D = cfg.k_pairs, cfg.act_dim, cfg.d_model

        self.state_enc   = AttentionBlock(cfg.n_layers, cfg.obs_dim, D)
        self.pair_tokens = ActionEmbeddings(K, D)
        self.cross       = CrossAttentionBlock(D)

        self.head_mu     = nn.Linear(D, A)
        self.head_logstd = nn.Linear(D, A)
        self.head_w      = nn.Linear(D, 1)

        self.mu_bias     = nn.Parameter(torch.zeros(K, A))
        self.logstd_bias = nn.Parameter(torch.zeros(K, A))
        self.alpha_offset= nn.Parameter(torch.zeros(K))

        self._init_weights()

    def _init_weights(self):
        K, A = self.cfg.k_pairs, self.cfg.act_dim
        with torch.no_grad():
            self.head_logstd.bias.data.fill_(math.log(0.2))
            centers = torch.linspace(-2.0, 2.0, K)
            self.mu_bias.copy_(centers.unsqueeze(1).expand(K, A))
            self.logstd_bias.zero_()
            self.alpha_offset.zero_()

    def forward(self, state):
        if state.dim()==2: state = state.unsqueeze(1)  # [B,1,obs]
        S = self.state_enc(state)                       # [B,1,D]
        P = self.pair_tokens(state.size(0))             # [B,K,D]
        H = self.cross(S, P)                            # [B,K,D]

        base_mu     = self.head_mu(H)                   # [B,K,A]
        base_logstd = torch.clamp(self.head_logstd(H), -5.0, 2.0)
        w_logit     = self.head_w(H).squeeze(-1)        # [B,K]

        mu     = base_mu + self.mu_bias.unsqueeze(0)    # [B,K,A]
        logstd = torch.clamp(base_logstd + self.logstd_bias.unsqueeze(0), -5.0, 2.0)
        w_logit= w_logit + self.alpha_offset.unsqueeze(0)
        return mu, logstd, w_logit

    def split_and_normalize_weights(self, w_logits):
        B,K = w_logits.shape
        k = K//2
        α_raw, β_raw = w_logits[:, :k], w_logits[:, k:]
        α = F.softplus(α_raw)      # >=0
        β = -F.softplus(β_raw)     # <=0
        total = α.sum(-1, keepdim=True) + β.abs().sum(-1, keepdim=True) + 1e-12
        return α/total, β/total     # (B,k), (B,k)

    def gaussian_log_prob(self, x, mu, log_std):
        var = torch.exp(2*log_std)
        log_norm = -0.5*(math.log(2*math.pi) + 2*log_std)
        return (log_norm - 0.5*(x - mu)**2 / var).sum(-1)

    @torch.no_grad()
    def sample_action(self, state, deterministic=False):
        mu, log_std, w_logits = self.forward(state)     # (B,K,A),(B,K,A),(B,K)
        B,K,A = mu.shape
        α, β = self.split_and_normalize_weights(w_logits)
        mix_prob = torch.cat([α, β.abs()], dim=-1)
        mix_prob = mix_prob / mix_prob.sum(-1, keepdim=True)

        if deterministic:
            idx = torch.argmax(mix_prob, dim=-1)
            pre = mu[torch.arange(B, device=mu.device), idx, :]
            a = torch.tanh(pre)
            return a, torch.zeros(B, device=mu.device)

        g = -torch.log(-torch.log(torch.rand_like(mix_prob)+1e-8)+1e-8)
        logits = torch.log(mix_prob+1e-8) + g
        idx = torch.argmax(logits, dim=-1)
        onehot = F.one_hot(idx, num_classes=K).float()

        eps = torch.randn(B, K, A, device=mu.device)
        pre_all = mu + torch.exp(log_std) * eps
        pre = torch.einsum("bk,bka->ba", onehot, pre_all)
        a = torch.tanh(pre)

        comp_logp = self.gaussian_log_prob(pre.unsqueeze(1).expand(-1,K,-1), mu, log_std)
        mix_logp = torch.log(torch.sum(mix_prob * torch.exp(comp_logp), dim=-1) + 1e-12)
        tanh_corr = torch.sum(torch.log(1 - a*a + 1e-12), dim=-1)
        log_pi = mix_logp - tanh_corr
        return a, log_pi

# ------------------------------------------------------------
# Critic & Buffer
# ------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, sdim, adim, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sdim+adim, h), nn.ReLU(),
            nn.Linear(h,h), nn.ReLU(),
            nn.Linear(h,1)
        )
    def forward(self, s,a): return self.net(torch.cat([s,a], dim=-1))

class Critic(nn.Module):
    def __init__(self, sdim, adim, h=256):
        super().__init__()
        self.q1, self.q2 = QNet(sdim,adim,h), QNet(sdim,adim,h)
    def forward(self, s,a): return self.q1(s,a), self.q2(s,a)
    def soft_update(self, tgt, tau):
        with torch.no_grad():
            for p,tp in zip(self.parameters(), tgt.parameters()):
                tp.data.mul_(1-tau).add_(tau*p.data)

class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size, device):
        self.device = device
        self.obs  = np.zeros((size, obs_dim), np.float32)
        self.obs2 = np.zeros((size, obs_dim), np.float32)
        self.acts = np.zeros((size, act_dim), np.float32)
        self.rews = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.ptr, self.size, self.max_size = 0,0,size
    def store(self, s,a,r,s2,d):
        self.obs[self.ptr]=s; self.acts[self.ptr]=a; self.rews[self.ptr]=r
        self.obs2[self.ptr]=s2; self.done[self.ptr]=d
        self.ptr=(self.ptr+1)%self.max_size; self.size=min(self.size+1,self.max_size)
    def sample_batch(self, bs):
        idx = np.random.randint(0, self.size, size=bs)
        batch=dict(obs=self.obs[idx], obs2=self.obs2[idx], acts=self.acts[idx], rews=self.rews[idx], done=self.done[idx])
        return {k: torch.as_tensor(v, device=self.device) for k,v in batch.items()}

# ------------------------------------------------------------
# Trainer (CSV + Smoothed Plot)
# ------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.env = gym.make(cfg.env_name)
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])

        self.policy = SignedMixturePolicy(cfg).to(cfg.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic)
        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic= torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), device=cfg.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        # dirs
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name); os.makedirs(self.run_dir, exist_ok=True)
        self.fig_dir = os.path.join(self.run_dir, "pdf"); os.makedirs(self.fig_dir, exist_ok=True)
        self.video_path = os.path.join(self.fig_dir, "dual_state_evolution.mp4")
        self.writer = imageio.get_writer(self.video_path, fps=cfg.video_fps)

        # CSV init
        self.csv_path = os.path.join(self.run_dir, "train_log.csv")
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp","step","episode","episode_return","q_loss","policy_loss","alpha","log_pi"])
        self.plot_path = os.path.join(self.run_dir, "training_curve.png")

        print(f"🧾 Logging to {self.csv_path}")

    # -------- RL loop --------
    def train(self):
        cfg = self.cfg
        obs,_ = self.env.reset(seed=cfg.seed)
        ep_ret, ep_len, ep_idx = 0.0, 0, 0

        for step in range(1, cfg.max_steps+1):
            # action
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                # mixture sampling
                a_t, _ = self.policy.sample_action(s, deterministic=False)
                act = a_t.detach().cpu().numpy()[0]

            nobs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, nobs, float(done or trunc))
            obs = nobs; ep_ret += rew; ep_len += 1

            # reward-driven shaping on σ (abs-scale, sign-agnostic)
            if step >= cfg.update_after:
                self.reward_shaping_full(obs, act, rew)

            # SAC updates
            q_loss = p_loss = alpha_v = logpi_v = None
            if step >= cfg.update_after and step % cfg.update_every == 0:
                q_loss, p_loss, alpha_v, logpi_v = self._update_sac(cfg.batch_size)

            # save frames
            if step % cfg.eval_interval == 0:
                self.save_dual_state_frame(step)
            if step % cfg.video_interval == 0:
                frame = self.save_dual_state_frame(step)
                self.writer.append_data(imageio.imread(frame))

            # episode end
            if done or trunc:
                ep_idx += 1
                self._append_csv(step, ep_idx, ep_ret, q_loss, p_loss, alpha_v, logpi_v)
                # periodic plot update
                if step % cfg.plot_interval == 0:
                    self._update_plot(cfg.smooth_N)
                print(f"[{cfg.env_name}] step={step:,} | ep={ep_idx} | return={ep_ret:.1f} | len={ep_len}")
                ep_ret, ep_len = 0.0, 0
                obs,_ = self.env.reset()

        # final plot
        self._update_plot(cfg.smooth_N)
        try: self.writer.close()
        except: pass
        print(f"✅ Training finished: {self.csv_path}")
        
        
        
        try:
            self._update_plot(self.cfg.smooth_N)
            print(f"✅ Final training curve saved → {self.plot_path}")
        except Exception as e:
            print(f"⚠️ Final plot failed: {e}")
        finally:
            try: self.writer.close()
            except: pass
                
        

    # -------- SAC update --------
    def _update_sac(self, batch_size):
        cfg = self.cfg
        batch = self.buffer.sample_batch(batch_size)
        s,a,r,sn,d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # critic
        q1,q2 = self.critic(s,a)
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn)
            tq1,tq2 = self.target(sn,a2)
            tq = torch.min(tq1,tq2).squeeze(-1)
            alpha = self.log_alpha.exp().clamp(1e-6, 100)
            y = r + cfg.gamma*(1.0-d)*(tq - alpha*logp2)
        q_loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True); q_loss.backward(); self.opt_critic.step()

        # actor
        a_pi, log_pi = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha * log_pi - q_pi).mean()
        self.opt_actor.zero_grad(set_to_none=True); policy_loss.backward(); self.opt_actor.step()

        # alpha
        target_entropy = -cfg.act_dim
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True); alpha_loss.backward(); self.opt_alpha.step()

        # soft update
        self.critic.soft_update(self.target, cfg.tau)
        return q_loss.item(), policy_loss.item(), alpha.item(), log_pi.mean().item()

    # -------- CSV append --------
    def _append_csv(self, step, ep_idx, ep_ret, q_loss, p_loss, alpha_v, logpi_v):
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                step,
                ep_idx,
                round(ep_ret, 3),
                f"{q_loss:.6f}" if q_loss is not None else "",
                f"{p_loss:.6f}" if p_loss is not None else "",
                f"{alpha_v:.6f}" if alpha_v is not None else "",
                f"{logpi_v:.6f}" if logpi_v is not None else ""
            ])

    # -------- Smoothed plot (moving mean ± σ) --------
    def _update_plot(self, N):
        try:
            df = pd.read_csv(self.csv_path)
            if df.empty or "episode_return" not in df.columns: return
            vals = df["episode_return"].dropna().astype(float).to_numpy()
            steps = df["step"].dropna().astype(int).to_numpy()
            # align lengths (one row per episode)
            steps = steps[:len(vals)]
            if len(vals) < 3: return

            N = max(3, min(N, len(vals)))  # clamp
            # rolling mean (window N), std over same window
            means = np.convolve(vals, np.ones(N)/N, mode="valid")
            stds  = np.array([np.std(vals[i-N+1:i+1]) for i in range(N-1, len(vals))])
            steps_end = steps[N-1:]  # use window-end step as x

            plt.figure(figsize=(8,5))
            x = steps_end / 1e6
            plt.plot(x, means, lw=2, color="orange", label=f"Moving Mean (N={N})")
            plt.fill_between(x, means-stds, means+stds, color="orange", alpha=0.30, label="±σ")
            plt.title(f"{self.cfg.env_name} — Smoothed Return")
            plt.xlabel("Steps (×1e6)"); plt.ylabel("Return")
            plt.grid(True, alpha=0.3); plt.legend()
            plt.tight_layout()
            plt.savefig(self.plot_path, dpi=200); plt.close()
            print(f"📈 Updated plot → {self.plot_path}")
        except Exception as e:
            print(f"⚠️ Plot update failed: {e}")

    # -------- Reward-driven σ shaping (sign-agnostic magnitude) --------
    @torch.no_grad()
    def reward_shaping_full(self, state_np, act_np, rew):
        cfg = self.cfg
        s = torch.tensor(state_np, device=cfg.device, dtype=torch.float32).unsqueeze(0)
        a = torch.tensor(act_np,   device=cfg.device, dtype=torch.float32).unsqueeze(0)

        mu, logstd, w_logits = self.policy.forward(s)   # (1,K,A),(1,K,A),(1,K)
        mu = mu[0]; logstd = logstd[0]; w_logits = w_logits[0]  # (K,A),(K,A),(K)
        sigma = torch.exp(logstd)

        α, β = self.policy.split_and_normalize_weights(w_logits.unsqueeze(0))
        α, β = α[0], β[0]
        alpha_full = torch.cat([α, (1e-12 - β)])  # (K,)

        # magnitude-based scaling
        best = float(cfg.best_return.get(cfg.env_name, 1.0))
        worst = float(cfg.worst_return.get(cfg.env_name, best))
        if rew >= 0:
            rel = min(max(rew / max(best, 1e-6), 0.0), 1.0)
        else:
            rel = min(max(abs(rew) / max(worst, 1e-6), 0.0), 1.0)
        t = 1.0 - 2.0*rel  # rel↑ -> t↓(neg) -> sigma↓

        # locality + side emphasis
        dist = torch.norm(a - mu, dim=-1, keepdim=True)     # (K,1)
        w = torch.exp(-(dist**2) / cfg.tau_dist)            # (K,1)
        if rew >= 0:
            p_side = alpha_full.unsqueeze(-1)               # (K,1)
        else:
            p_side = (1.0 - alpha_full).unsqueeze(-1)       # (K,1)

        # μ update (keep as-is)
        scale_r = cfg.eps_scale_r + (1.0 - cfg.eps_scale_r) * rel
        dmu = cfg.beta_mu * w * p_side * (a - mu) * scale_r
        self.policy.mu_bias.data += dmu.squeeze(1)

        # α update (keep as-is)
        closeness = torch.exp(-torch.sum((mu - a)**2, dim=-1) / 4.0)
        dα = ((1.0 if rew >= 0 else -1.0) * closeness)
        dα = torch.clamp(dα * cfg.beta_alpha * (1.0 + math.log1p(max(rel*best,1e-6))), -0.03, 0.03)
        self.policy.alpha_offset.data += dα
        self.policy.alpha_offset.data.clamp_(-3.0, 3.0)

        # σ update (sign-agnostic)
        dsigma = cfg.var_rate * t * w * p_side * sigma
        sigma_new = torch.clamp(sigma + dsigma.squeeze(1), cfg.sigma_min, cfg.sigma_max)
        base_logstd = (logstd - self.policy.logstd_bias)
        target_logstd_bias = torch.log(sigma_new + 1e-12) - base_logstd
        self.policy.logstd_bias.data = torch.clamp(target_logstd_bias, -5.0, 2.0)

    # -------- Minimal PCA frame (for continuity) --------


    @torch.no_grad()
    def save_dual_state_frame(self, step: int):
        cfg = self.cfg
        K = cfg.k_pairs

        # --- 1. Get μ, σ, α ---
        mu_full = self.policy.mu_bias.detach().cpu().numpy()       # [K, A]
        logstd_full = self.policy.logstd_bias.detach().cpu().numpy() # [K, A]
        sigma_full = np.exp(logstd_full)
        alpha_raw = torch.sigmoid(self.policy.alpha_offset).detach().cpu().numpy()  # [K]

        # --- 2. PCA to 2D for visualization axes ---
        pca = PCA(n_components=2)
        mu2d = pca.fit_transform(mu_full)  # [K, 2]

        # --- 3. Grid for density rendering ---
        x = np.linspace(mu2d[:, 0].min() - 2, mu2d[:, 0].max() + 2, 260)
        y = np.linspace(mu2d[:, 1].min() - 2, mu2d[:, 1].max() + 2, 260)
        X, Y = np.meshgrid(x, y)
        Zp = np.zeros_like(X)  # positive density
        Zn = np.zeros_like(X)  # negative density

        # --- 4. Compute GMM surface ---
        for k in range(K):
            mx, my = mu2d[k]
            sx = max(0.1, float(sigma_full[k, 0] if sigma_full.shape[1] > 0 else 1.0))
            sy = max(0.1, float(sigma_full[k, 1] if sigma_full.shape[1] > 1 else 1.0))
            alpha = alpha_raw[k]
            # 2D Gaussian PDF
            G = np.exp(-((X - mx)**2 / (2 * sx**2) + (Y - my)**2 / (2 * sy**2))) / (2 * np.pi * sx * sy)
            Zp += alpha * G
            Zn += (1.0 - alpha) * G

        # Normalize for visualization clarity
        if Zp.max() > 0: Zp /= Zp.max()
        if Zn.max() > 0: Zn /= Zn.max()

        # --- 5. Draw 3D dual surface ---
        fig = plt.figure(figsize=(12, 6.8))
        ax = fig.add_subplot(111, projection='3d')

        ax.plot_surface(X, Y, Zp, cmap='Reds', alpha=0.65, linewidth=0, antialiased=True)
        ax.plot_surface(X, Y, -Zn, cmap='Blues', alpha=0.65, linewidth=0, antialiased=True)
        ax.scatter(mu2d[:, 0], mu2d[:, 1], np.zeros(K), c='k', marker='x', s=40)

        ax.set_title(f"PCA Projected μ Bias (3D Dual Density) — step {step}", fontsize=11)
        ax.set_xlabel("PCA dim 1")
        ax.set_ylabel("PCA dim 2")
        ax.set_zlabel("Density (+ / -)")
        ax.set_zlim(-1, 1)

        out = os.path.join(self.fig_dir, f"pca_mu_{step:06d}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=160)
        plt.close(fig)
        print(f"🧩 3D dual surface saved → {out}")
        return out


# ------------------------------------------------------------
# Main (GPU-parallel, per GPU = 3 runs)
# ------------------------------------------------------------
def run_experiment(env, device_id, run_idx):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    cfg = CFG(env_name=env,
              run_name=f"{env}_SignedGMM_SAC_v7_gpu{device_id}_run{run_idx}",
              device="cuda:0")  # inside process, visible GPU is :0
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)
    print(f"\n🚀 Start {env} | GPU:{device_id} | run{run_idx}")
    tr = Trainer(cfg); tr.train()
    return env, device_id, run_idx

def main():
    envs = ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"]
    gpu_ids = [1,2,3]           # 사용 GPU들
    per_gpu = 3                   # ⬅️ 각 GPU당 동시 실행 개수
    total_runs = per_gpu * len(gpu_ids)

    # 실험 목록 확장 (환경을 순환하며 run 이름만 다르게)
    expanded = []
    for i in range(total_runs):
        expanded.append((envs[i % len(envs)], gpu_ids[i % len(gpu_ids)], i % per_gpu))

    print("🧠 Assignment Table:")
    for env, gpu, ridx in expanded:
        print(f"  • {env:<14} → GPU:{gpu} (run{ridx})")

    with ProcessPoolExecutor(max_workers=total_runs) as executor:
        futs = [executor.submit(run_experiment, env, gpu, ridx) for env, gpu, ridx in expanded]
        for fut in as_completed(futs):
            env, gpu, ridx = fut.result()
            print(f"✅ Finished {env} on GPU:{gpu} (run{ridx})")

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
