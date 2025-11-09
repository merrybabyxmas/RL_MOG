# ============================================================
# 📦 Signed-GMM SAC (Full Visualization + Training; pair_tokens-only render)
# ============================================================
import os, math, json, copy, random, time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import imageio
import matplotlib
matplotlib.use("Agg")  # ✅ 멀티프로세스 안전 백엔드
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
    beta_mu: float = 0.001
    beta_alpha: float = 0.01
    tau_dist: float = 8.0
    repel_scale: float = 0.4
    rc_momentum: float = 0.15
    var_rate: float = 0.12
    sigma_min: float = 0.05
    sigma_max: float = 3.0
    eps_scale_r: float = 0.1
    best_return: dict = None

    def __post_init__(self):
        if self.best_return is None:
            self.best_return = {
                "Hopper-v4": 3800.0,
                "HalfCheetah-v4": 12000.0,
                "Walker2d-v4": 5200.0,
                "Ant-v4": 7000.0,
                "Humanoid-v4": 10000.0,
            }

    save_dir: str = "./runs/signed_gmm_sac_v10"
    run_name: str = "Humanoid_SignedGMM_SAC_v10"
    seed: int = 42

# ------------------------------------------------------------
# Small attention trunk (간결)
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
# Policy: pair_tokens 로 μ, per-pair alpha_offset 로 α
# ------------------------------------------------------------
class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model)*0.02)  # [K,D]
    def forward(self, B):  # [B,K,D]
        return self.tokens.unsqueeze(0).expand(B, -1, -1)

class SignedMixturePolicy(nn.Module):
    """
    head_mu/logstd: state-의존 base
    mu_bias(K,A), logstd_bias(K,A): state-독립 전차원 바이어스(초기화/학습은 여기 반영)
    alpha_offset(K): pair 책임도 바이어스
    pair_tokens[:, :2]은 시각화용 좌표만 담당 (학습 X)
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        K, A, D = cfg.k_pairs, cfg.act_dim, cfg.d_model

        self.state_enc   = AttentionBlock(cfg.n_layers, cfg.obs_dim, D)
        self.pair_tokens = ActionEmbeddings(K, D)       # 시각화용 좌표 보관
        self.cross       = CrossAttentionBlock(D)

        self.head_mu     = nn.Linear(D, A)
        self.head_logstd = nn.Linear(D, A)
        self.head_w      = nn.Linear(D, 1)

        # === 전차원 바이어스 ===
        self.mu_bias     = nn.Parameter(torch.zeros(K, A))
        self.logstd_bias = nn.Parameter(torch.zeros(K, A))
        self.alpha_offset= nn.Parameter(torch.zeros(K))

        # 2D 시각화 전용 sigma (그림에서만 사용)
        self.pair_sigma_2d = nn.Parameter(torch.full((K,2), 1.0))

        self._init_tokens_and_bias()

    def _init_tokens_and_bias(self):
        K, A, D = self.cfg.k_pairs, self.cfg.act_dim, self.cfg.d_model
        with torch.no_grad():
            # 시각화용 토큰은 작은 노이즈
            self.pair_tokens.tokens.normal_(std=0.02)

            # head 가중 안정화
            self.head_logstd.bias.data.fill_(math.log(0.2))
            self.head_w.bias.data.zero_()
            self.head_w.weight.data.zero_()

            # === 전차원 μ를 pair별 균등 그리드 값으로 초기화 ===
            # ex) [-2, ..., 2] 범위의 K개 값(각 pair의 중심)을 모든 action 차원에 동일 복제
            centers = torch.linspace(-2.0, 2.0, K)            # [K]
            grid_mu = centers.unsqueeze(1).expand(K, A)       # [K, A]
            self.mu_bias.copy_(grid_mu)                       # 전차원 초기화
            self.logstd_bias.zero_()
            self.alpha_offset.zero_()
            self.pair_sigma_2d.data.fill_(1.0)

    def forward(self, state):
        if state.dim()==2: state = state.unsqueeze(1)  # [B,1,obs]
        S = self.state_enc(state)                       # [B,1,D]
        P = self.pair_tokens(state.size(0))             # [B,K,D]
        H = self.cross(S, P)                            # [B,K,D]

        base_mu     = self.head_mu(H)                   # [B,K,A]
        base_logstd = torch.clamp(self.head_logstd(H), -5.0, 2.0)  # [B,K,A]
        w_logit     = self.head_w(H).squeeze(-1)        # [B,K]

        # === 전차원 바이어스 적용 ===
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
        self.target = copy.deepcopy(self.critic)
        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        # 🔥 logstd도 gradient로 학습됨
        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        # α 자동 조절 파라미터
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), device=cfg.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        self.target_entropy = -float(cfg.act_dim)

        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.fig_dir = os.path.join(self.run_dir, "pdf")
        os.makedirs(self.fig_dir, exist_ok=True)
        self.video_path = os.path.join(self.fig_dir, "dual_state_evolution.mp4")
        self.writer = imageio.get_writer(self.video_path, fps=cfg.video_fps)

        self.reward_log = []
        self.save_dual_state_frame(step=0, include_tokens=True)

    # ============================================================
    # 🔥 Main training loop (Hybrid σ update)
    # ============================================================
    def train(self):
        cfg = self.cfg
        obs, _ = self.env.reset(seed=cfg.seed)
        ep_ret, ep_len = 0.0, 0

        for step in range(1, cfg.max_steps + 1):
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                a, _ = self.policy.sample_action(s)
                act = a[0].detach().cpu().numpy()

            nobs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, nobs, float(done or trunc))
            obs = nobs
            ep_ret += rew
            ep_len += 1

            # ------------------ RL updates ------------------
            if step >= cfg.update_after:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    q_loss, p_loss, alpha_val = self._update_sac(batch)

                # 🔧 reward-based sigma scaling (보조 보정)
                self.reward_shaping_full(obs, act, rew)

            # ---------------- Visualization ----------------
            if step % cfg.eval_interval == 0:
                self.save_dual_state_frame(step)
                self.save_training_curve(realtime=True)
            if step % cfg.video_interval == 0:
                frame = self.save_dual_state_frame(step)
                self.writer.append_data(imageio.imread(frame))

            if done or trunc:
                self.reward_log.append(ep_ret)
                print(f"[Episode] step={step}, return={ep_ret:.1f}, len={ep_len}")
                ep_ret, ep_len = 0.0, 0
                obs, _ = self.env.reset()

        self.save_training_curve(realtime=False)

    # ============================================================
    # 🔥 SAC update with σ learned by gradient
    # ============================================================
    def _update_sac(self, batch):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # ---------------- Critic update ----------------
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn)
            tq1, tq2 = self.target(sn, a2)
            q_target = torch.min(tq1, tq2) - self.log_alpha.exp() * logp2.unsqueeze(-1)
            y = r.unsqueeze(-1) + cfg.gamma * (1 - d.unsqueeze(-1)) * q_target

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        self.opt_critic.step()

        # ---------------- Policy update ----------------
        a_pi, log_pi = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi)
        policy_loss = (self.log_alpha.exp() * log_pi.unsqueeze(-1) - q_pi).mean()

        self.opt_actor.zero_grad()
        policy_loss.backward()
        self.opt_actor.step()

        # ---------------- Alpha temperature update ----------------
        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        # Soft update target critic
        self.critic.soft_update(self.target, cfg.tau)

        return critic_loss.item(), policy_loss.item(), self.log_alpha.exp().item()

    # ============================================================
    # 🔥 Reward-based σ scaling (보조 역할)
    # ============================================================
    @torch.no_grad()
    def reward_shaping_full(self, state_np, act_np, rew):
        cfg = self.cfg
        s = torch.tensor(state_np, device=cfg.device, dtype=torch.float32).unsqueeze(0)
        a = torch.tensor(act_np, device=cfg.device, dtype=torch.float32).unsqueeze(0)

        mu, logstd, w_logits = self.policy.forward(s)
        mu, logstd, w_logits = mu[0], logstd[0], w_logits[0]
        sigma = torch.exp(logstd)

        # 보상 스케일 계산
        rel = float(min(abs(rew) / max(cfg.best_return[cfg.env_name], 1e-6), 1.0))
        t = 2.0 * rel - 1.0  # [-1,1]
        dist = torch.norm(a - mu, dim=-1, keepdim=True)
        w = torch.exp(-(dist ** 2) / cfg.tau_dist)
        α, β = self.policy.split_and_normalize_weights(w_logits.unsqueeze(0))
        α, β = α[0], β[0]
        alpha_full = torch.cat([α, (1e-12 - β)])
        p_side = alpha_full.unsqueeze(-1) if rew >= 0 else (1.0 - alpha_full).unsqueeze(-1)

        # 🔧 gradient 후 σ scaling (soft modulation)
        scale_factor = 1.0 - 0.15 * t * w * p_side
        sigma_scaled = torch.clamp(sigma * scale_factor, cfg.sigma_min, cfg.sigma_max)
        self.policy.logstd_bias.data = torch.log(sigma_scaled + 1e-12)

    # ============================================================
    # save_training_curve (기존 그대로)
    # ============================================================
    def save_training_curve(self, realtime=False):
        cfg = self.cfg
        rewards = np.array(self.reward_log)
        if len(rewards) < 2:
            return
        N = max(5, len(rewards) // 20)
        smoothed = np.convolve(rewards, np.ones(N) / N, mode="valid")
        std = np.std(rewards)
        ci95 = 1.96 * std / np.sqrt(len(rewards))
        steps = np.linspace(0, cfg.max_steps, len(smoothed))
        plt.figure(figsize=(8, 5))
        plt.plot(steps / 1e6, smoothed, label=f"{cfg.env_name} (moving avg N={N})", color="orange", lw=2)
        plt.fill_between(steps / 1e6, smoothed - ci95, smoothed + ci95, color="orange", alpha=0.3)
        plt.title(f"{cfg.env_name} — Return vs Steps")
        plt.xlabel("Steps (×1e6)")
        plt.ylabel("Return")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(self.run_dir, f"training_curve_{cfg.env_name}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        if not realtime:
            print(f"📊 Saved final training curve → {out_path}")

    @torch.no_grad()
    def save_dual_state_frame(self, step: int, include_tokens: bool=False):
        cfg = self.cfg
        K = cfg.k_pairs

        mu_full = self.policy.mu_bias.detach().cpu().numpy()  # [K, A]
        pca = PCA(n_components=2)
        mu2d = pca.fit_transform(mu_full)                      # [K, 2]
        sigma2d = self.policy.pair_sigma_2d.detach().cpu().numpy()  # [K,2]
        alpha = torch.sigmoid(self.policy.alpha_offset).detach().cpu().numpy()

        x = np.linspace(mu2d[:,0].min()-2, mu2d[:,0].max()+2, 260)
        y = np.linspace(mu2d[:,1].min()-2, mu2d[:,1].max()+2, 260)
        X, Y = np.meshgrid(x, y)
        Zp = np.zeros_like(X); Zn = np.zeros_like(X)

        for k in range(K):
            mx, my = mu2d[k]
            sx, sy = max(0.1, float(sigma2d[k,0])), max(0.1, float(sigma2d[k,1]))
            G = np.exp(-((X-mx)**2/(2*sx**2) + (Y-my)**2/(2*sy**2))) / (2*np.pi*sx*sy)
            Zp += alpha[k]*G
            Zn += (1.0 - alpha[k])*G

        if Zp.max()>0: Zp/=Zp.max()
        if Zn.max()>0: Zn/=Zn.max()

        fig = plt.figure(figsize=(12, 6.8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y,  Zp, cmap='Reds',  alpha=0.65, linewidth=0, antialiased=True)
        ax.plot_surface(X, Y, -Zn, cmap='Blues', alpha=0.65, linewidth=0, antialiased=True)
        ax.scatter(mu2d[:,0], mu2d[:,1], np.zeros(K), c='k', marker='x', s=40)
        ax.set_title(f"PCA Projected μ Bias — step {step}")
        ax.set_xlabel("PCA dim 1"); ax.set_ylabel("PCA dim 2")
        ax.set_zlim(-1, 1)
        out = os.path.join(self.fig_dir, f"pca_mu_{step:06d}.png")
        plt.savefig(out, dpi=160); plt.close()
        print(("📊 initial" if include_tokens else "🧩 saved"), "PCA frame:", out)
        return out





# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing, os, random, torch, numpy as np
import matplotlib.pyplot as plt

def run_experiment(env, device_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    cfg = CFG(env_name=env,
              run_name=f"{env}_SignedGMM_SAC_v7_gpu{device_id}",
              device="cuda:2")  # 프로세스 내부에서는 cuda:0으로 인식됨
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    print(f"\n🚀 Start {env} on GPU:{device_id}")
    tr = Trainer(cfg)
    tr.train()
    tr.close()
    return env, device_id, np.array([r["return"] for r in tr.reward_log])


def main():
    envs = ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"]
    gpu_ids = [1,2,3]  # GPU 0~2
    all_curves = multiprocessing.Manager().dict()

    # GPU 순환 배정
    assign_table = [(env, gpu_ids[i % len(gpu_ids)]) for i, env in enumerate(envs)]
    print("🧠 Assignment Table:")
    for env, gpu in assign_table:
        print(f"  • {env:<14} → GPU:{gpu}")

    # 병렬 실행 (GPU당 하나씩 동시에)
    with ProcessPoolExecutor(max_workers=len(assign_table)) as executor:
        futures = [
            executor.submit(run_experiment, env, gpu)
            for env, gpu in assign_table
        ]
        for fut in as_completed(futures):
            env, gpu, rewards = fut.result()
            all_curves[env] = rewards
            print(f"✅ Finished {env} on GPU:{gpu}, episodes={len(rewards)}")

    # ---------------- Plot: MuJoCo Benchmark (subplot version) ----------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]

    for i, env in enumerate(envs):
        ax = axes[i]
        if env not in all_curves or len(all_curves[env]) == 0:
            ax.set_visible(False)
            continue
        r = np.array(all_curves[env])
        steps = np.arange(len(r))
        mean = r
        std = np.std(r)
        ci95 = 1.96 * std / np.sqrt(len(r))
        ax.plot(steps / 1e6, mean, color=colors[i], lw=2)
        ax.fill_between(steps / 1e6, mean - ci95, mean + ci95, color=colors[i], alpha=0.25)
        ax.set_title(env, fontsize=12)
        ax.set_xlabel("Steps (×1e6)")
        ax.set_ylabel("Return")
        ax.grid(True, alpha=0.3)

    # 빈 subplot 제거
    for j in range(len(envs), len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Signed-GMM SAC — MuJoCo Benchmark (per-environment)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs("./runs", exist_ok=True)
    out_path = "./runs/mujoco_benchmark_subplots.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\n✅ Saved subplot benchmark figure → {out_path}")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    main()

