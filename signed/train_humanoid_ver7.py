# ============================================================
# 📦 Signed-GMM SAC (Full-dim μ/σ shaping + Entropy SAC + best_return scaling)
# ============================================================
import os, math, json, copy, random, time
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
    k_pairs: int = 12              # K (양/음 합쳐 K개)
    obs_dim: int = 376             # env로 갱신됨
    act_dim: int = 17              # env로 갱신됨
    device: str = "cuda:2" if torch.cuda.is_available() else "cpu"

    # SAC
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    target_entropy_scale: float = 1.0  # target_entropy = -act_dim * scale
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2

    # Replay/loop
    buffer_size: int = 1_000_000
    max_steps: int = 10_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000
    video_interval: int = 100_000
    video_fps: int = 8

    # Shaping 하이퍼
    beta_mu: float = 0.002         # μ 이동 강도
    beta_alpha: float = 0.01       # α 책임도 이동 강도
    tau_dist: float = 8.0          # 가까움 가중 커널 분산
    var_rate: float = 0.12         # σ 업데이트 강도
    sigma_min: float = 0.05
    sigma_max: float = 3.0
    eps_scale_r: float = 0.1       # mean 이동 최소 강도 (rel=0일 때)

    # 환경별 best_return (상대 보상 스케일링에 사용)
    best_return: dict = None

    # 저장
    save_dir: str = "./runs/signed_gmm_sac_fullaction"
    run_name: str = "SignedGMM_SAC_fullaction"
    seed: int = 42


# ------------------------------------------------------------
# Attention / Blocks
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
# Policy: mixture head + train-time shaping biases (full-dim)
# ------------------------------------------------------------
class ActionEmbeddings(nn.Module):
    def __init__(self, k, d_model):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(k, d_model)*0.02)
    def forward(self, B):
        return self.tokens.unsqueeze(0).expand(B, -1, -1)


class SignedMixturePolicy(nn.Module):
    """
    - head_mu / head_logstd / head_w: 상태-의존 base 파라미터
    - mu_bias(K,A), logstd_bias(K,A): shaping이 직접 갱신하는 **전차원** 바이어스
      (상태와 무관하게 pair별로 전 차원에 적용되어 base를 보정)
    - alpha_offset(K): 책임도 바이어스
    - pair_tokens[:, :2]은 시각화용 2D μ 위치 (렌더용)
    """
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

        # Shaping biases (full-dim)
        self.mu_bias     = nn.Parameter(torch.zeros(K, A))
        self.logstd_bias = nn.Parameter(torch.zeros(K, A))

        self.alpha_offset = nn.Parameter(torch.zeros(K))
        # 2D 렌더용 σ/μ는 유지(시각화)
        self.pair_sigma_2d = nn.Parameter(torch.full((K,2), 1.0))

        self._init_tokens()

    def _init_tokens(self):
        """
        전 차원(A)에 대해 균등 초기화된 μ_bias를 생성.
        pair_tokens는 작은 랜덤으로 두되, mu_bias를 균등 grid로 초기화.
        """
        K, A, D = self.cfg.k_pairs, self.cfg.act_dim, self.cfg.d_model
        side = int(math.ceil(math.sqrt(K)))

        # pair_tokens는 latent용이므로 작은 노이즈로 초기화
        with torch.no_grad():
            self.pair_tokens.tokens.normal_(std=0.02)
            self.head_logstd.bias.data.fill_(math.log(0.2))
            self.head_w.bias.data.zero_()
            self.head_w.weight.data.zero_()

        # 전차원 action μ 초기화 (균등 분포)
        grid_range = torch.linspace(-2.0, 2.0, K)  # 각 pair별 중심 값
        grid_mu = grid_range.unsqueeze(-1).expand(K, A)
        with torch.no_grad():
            self.mu_bias.copy_(grid_mu)
            self.logstd_bias.zero_()
            self.alpha_offset.zero_()

        # 시각화용 σ (전차원 초기 균등 상태)
        with torch.no_grad():
            self.pair_sigma_2d.data.fill_(1.0)

    def forward(self, state):
        if state.dim()==2: state=state.unsqueeze(1)       # (B,1,obs)
        S = self.state_enc(state)                          # (B,1,D)
        P = self.pair_tokens(state.size(0))                # (B,K,D)
        H = self.cross(S, P)                               # (B,K,D)

        base_mu     = self.head_mu(H)                      # (B,K,A)
        base_logstd = torch.clamp(self.head_logstd(H), -5.0, 2.0)  # (B,K,A)
        w_logit     = self.head_w(H).squeeze(-1)           # (B,K)

        # shaping bias 적용 (state-독립)
        mu     = base_mu + self.mu_bias.unsqueeze(0)       # (B,K,A)
        logstd = torch.clamp(base_logstd + self.logstd_bias.unsqueeze(0), -5.0, 2.0)
        w_logit = w_logit + self.alpha_offset.unsqueeze(0)

        return mu, logstd, w_logit

    # α(+), β(-) 정규화 (부호 유지)
    def split_and_normalize_weights(self, w_logits):
        # w_logits: (B,K)
        B,K = w_logits.shape
        k = K//2
        α_raw, β_raw = w_logits[:, :k], w_logits[:, k:]
        α = F.softplus(α_raw)         # >=0
        β = -F.softplus(β_raw)        # <=0
        total = α.sum(-1, keepdim=True) + β.abs().sum(-1, keepdim=True) + 1e-12
        α, β = α/total, β/total
        return α, β  # (B,k), (B,k)

    def gaussian_log_prob(self, x, mu, log_std):
        # x/mu/log_std: (B,K,A)
        var = torch.exp(2*log_std)
        log_norm = -0.5*(math.log(2*math.pi) + 2*log_std)
        return (log_norm - 0.5*(x - mu)**2 / var).sum(-1)  # (B,K)

    def sample_action(self, state, deterministic=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns: a (B,A) in [-1,1], log_pi (B,)
        mixture-of-Gaussian in pre-tanh space, then tanh transform.
        """
        mu, log_std, w_logits = self.forward(state)  # (B,K,A), (B,K,A), (B,K)
        B,K,A = mu.shape
        α, β = self.split_and_normalize_weights(w_logits)        # (B,k),(B,k)
        mix_prob = torch.cat([α, β.abs()], dim=-1)               # (B,K)
        mix_prob = mix_prob / mix_prob.sum(-1, keepdim=True)

        if deterministic:
            idx = torch.argmax(mix_prob, dim=-1)                 # (B,)
            pre = mu[torch.arange(B, device=mu.device), idx, :]  # (B,A)
            a = torch.tanh(pre)
            log_pi = torch.zeros(B, device=mu.device)
            return a, log_pi

        # sample index via Gumbel-Top1
        g = -torch.log(-torch.log(torch.rand_like(mix_prob)+1e-8)+1e-8)
        logits = torch.log(mix_prob+1e-8) + g
        idx = torch.argmax(logits, dim=-1)                       # (B,)
        onehot = F.one_hot(idx, num_classes=K).float()           # (B,K)

        eps = torch.randn(B, K, A, device=mu.device)
        pre_all = mu + torch.exp(log_std) * eps                  # (B,K,A)
        pre = torch.einsum("bk,bka->ba", onehot, pre_all)        # (B,A)
        a = torch.tanh(pre)                                      # (B,A)

        # log_pi with tanh correction (mixture approx.)
        # log sum_i p_i N(pre | mu_i, sigma_i) + log |det(da/dpre)|
        # mixture log-prob in pre-space:
        comp_logp = self.gaussian_log_prob(pre.unsqueeze(1).expand(-1,K,-1), mu, log_std)  # (B,K)
        mix_logp = torch.log(torch.sum(mix_prob * torch.exp(comp_logp), dim=-1) + 1e-12)   # (B,)
        # tanh correction: sum log(1 - tanh(pre)^2)
        tanh_correction = torch.sum(torch.log(1 - a*a + 1e-12), dim=-1)                   # (B,)
        log_pi = mix_logp - tanh_correction
        return a, log_pi


# ------------------------------------------------------------
# Critic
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
    def __init__(self, sdim, adim):
        super().__init__()
        self.q1, self.q2 = QNet(sdim,adim), QNet(sdim,adim)
    def forward(self, s,a): return self.q1(s,a), self.q2(s,a)
    def soft_update(self, tgt, tau):
        with torch.no_grad():
            for p,tp in zip(self.parameters(), tgt.parameters()):
                tp.data.mul_(1-tau).add_(tau*p.data)


# ------------------------------------------------------------
# Replay Buffer
# ------------------------------------------------------------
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
        if cfg.best_return is None:
            # 기본값(대략적인 스케일) — 프로젝트에 맞게 조정 가능
            cfg.best_return = {
                "Hopper-v4":        3800.0,
                "HalfCheetah-v4":  12000.0,
                "Walker2d-v4":      5200.0,
                "Ant-v4":           7000.0,
                "Humanoid-v4":     10000.0,
            }

        # Env
        self.env = gym.make(cfg.env_name)
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])

        # Models
        self.policy = SignedMixturePolicy(cfg).to(cfg.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim).to(cfg.device)
        self.target = copy.deepcopy(self.critic).to(cfg.device)

        # Optims
        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic= torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        # Entropy temperature (learned alpha)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), requires_grad=True, device=cfg.device)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

        # Buffer
        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        # IO
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.fig_dir = os.path.join(self.run_dir, "pdf"); os.makedirs(self.fig_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        # Logs
        self.reward_log = []
        self.eval_log = []
        self.train_log = []     # ← 추가

        self.best_eval = -float("inf")

        # Video
        self.video_path = os.path.join(self.fig_dir, "dual_state_evolution.mp4")
        self.writer = imageio.get_writer(self.video_path, fps=cfg.video_fps)

        # 첫 프레임
        self.save_dual_state_frame(0, include_tokens=True)

    # ---------------- SAC update steps ----------------
    def update(self, batch):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # ------- Critic -------
        with torch.no_grad():
            a2, logp2 = self.policy.sample_action(sn)
            tq1, tq2 = self.target(sn, a2)
            tq = torch.min(tq1, tq2).squeeze(-1)
            alpha = self.log_alpha.exp().clamp(1e-6, 100)
            y = r + cfg.gamma*(1.0 - d)*(tq - alpha*logp2)
        q1, q2 = self.critic(s, a)
        q_loss = F.mse_loss(q1.squeeze(-1), y) + F.mse_loss(q2.squeeze(-1), y)
        self.opt_critic.zero_grad(set_to_none=True)
        q_loss.backward()
        self.opt_critic.step()

        # ------- Actor -------
        a_pi, log_pi = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        alpha = self.log_alpha.exp().clamp(1e-6, 100)
        policy_loss = (alpha*log_pi - q_pi).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.opt_actor.step()

        # ------- Alpha (temperature) -------
        target_entropy = -cfg.act_dim * cfg.target_entropy_scale
        alpha_loss = -(self.log_alpha * (log_pi.detach() + target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        # Soft update
        self.critic.soft_update(self.target, cfg.tau)

        # ------- Logging for analysis -------
        self.train_log.append({
            "q_loss": float(q_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": float(alpha.item()),
            "log_pi": float(log_pi.mean().item())
        })



    # ---------------- Reward-driven full-dim shaping ----------------
    @torch.no_grad()
    def reward_shaping_full(self, state_np, act_np, rew):
        """
        전 차원(A)에서:
          - μ를 action 쪽으로 이동 (가까움 w × 부호 책임도 p_side × rel 스케일)
          - σ(|r| 상대) : |r|/best_return ↑ → 축소, ↓ → 확대
          - α는 보상 부호에 따라 강화/약화
        """
        cfg = self.cfg
        A = cfg.act_dim
        s = torch.tensor(state_np, device=cfg.device, dtype=torch.float32).unsqueeze(0)  # (1,obs)
        a = torch.tensor(act_np,   device=cfg.device, dtype=torch.float32).unsqueeze(0)  # (1,A)

        # Current mixture params for this state
        mu, logstd, w_logits = self.policy.forward(s)          # (1,K,A),(1,K,A),(1,K)
        mu = mu[0]; logstd = logstd[0]; w_logits = w_logits[0] # (K,A),(K,A),(K)
        K = mu.shape[0]
        sigma = torch.exp(logstd)                               # (K,A)

        # α / β(+/-) and mixing for side gating
        α, β = self.policy.split_and_normalize_weights(w_logits.unsqueeze(0))
        α, β = α[0], β[0]  # (k),(k)
        k = α.shape[0]
        alpha_full = torch.cat([α, (1e-12 - β)])  # (K,) — 양수 책임도 크기 (음수쪽은 |β|)

        # 가까움 가중치 (전차원)
        dist = torch.norm(a - mu, dim=-1, keepdim=True)        # (K,1)
        w = torch.exp(-(dist**2) / cfg.tau_dist)               # (K,1)

        # 상대 보상 스케일 (0..1)
        br = float(cfg.best_return.get(cfg.env_name, 1.0))
        rel = float(min(abs(rew)/max(br,1e-6), 1.0))           # [0,1]
        scale_r = cfg.eps_scale_r + (1.0 - cfg.eps_scale_r) * rel
        t = 2.0*rel - 1.0                                      # [-1,1], 클수록 축소

        # 부호별 책임도 가중치 (K,1)
        if rew >= 0:
            p_side = alpha_full.unsqueeze(-1)                  # positive 쪽
        else:
            p_side = (1.0 - alpha_full).unsqueeze(-1)          # negative 쪽

        # ----- μ 업데이트: action으로 이동 (전차원) -----
        dmu = cfg.beta_mu * w * p_side * (a - mu) * scale_r    # (K,1,A) broadcasting → (K,A)
        dmu = dmu.squeeze(1)
        # shaping은 state-독립 bias에 반영 (mu_bias)
        self.policy.mu_bias.data += dmu

        # ----- α 업데이트: 부호 강화/약화 (가깝고 클수록 크게) -----
        closeness = torch.exp(-torch.sum((mu - a)**2, dim=-1) / 4.0)  # (K,)
        dα = ((1.0 if rew >= 0 else -1.0) * closeness)
        dα = torch.clamp(dα * cfg.beta_alpha * (1.0 + math.log1p( max(rel*br,1e-6) )), -0.03, 0.03)
        self.policy.alpha_offset.data += dα
        self.policy.alpha_offset.data.clamp_(-3.0, 3.0)

        # ----- σ 업데이트: |r| 상대 → 축소/확대 (전차원) -----
        # Δσ = -var_rate * t * w * p_side * σ
        dsigma = -cfg.var_rate * t * w * p_side * sigma        # (K,1,A)
        dsigma = dsigma.squeeze(1)
        sigma_new = torch.clamp(sigma + dsigma, cfg.sigma_min, cfg.sigma_max)
        # logstd_bias를 업데이트해서 sigma_new를 맞춘다:
        # sigma_new = exp(base_logstd + logstd_bias)  ≈ exp(logstd) * exp(logstd_bias)
        # → logstd_bias_new = log(sigma_new) - base_logstd
        base_logstd = (logstd - self.policy.logstd_bias)  # base = current - bias
        target_logstd_bias = torch.log(sigma_new + 1e-12) - base_logstd
        self.policy.logstd_bias.data = torch.clamp(target_logstd_bias, -5.0, 2.0)

    # ---------------- Train loop ----------------
    def train(self):
        cfg = self.cfg
        obs,_ = self.env.reset(seed=cfg.seed)
        ep_ret, ep_len = 0.0, 0

        for step in range(1, cfg.max_steps+1):
            # Act
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                a, _ = self.policy.sample_action(s)
                act = a[0].detach().cpu().numpy()

            # Env step
            nobs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, nobs, float(done or trunc))
            obs = nobs; ep_ret += rew; ep_len += 1

            # Full-dim reward-driven shaping
            if step >= cfg.update_after:  # update-after 이후에만 적용 권장
                self.reward_shaping_full(obs, act, rew)

            # Updates
            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self.update(batch)

            # Viz & video
            if step % cfg.eval_interval == 0:
                self.save_dual_state_frame(step)
                
                
            if step % (cfg.eval_interval // 100) == 0:
                self.log_gmm_distribution(step)

            if step % cfg.video_interval == 0:
                png = self.save_dual_state_frame(step)
                self.writer.append_data(imageio.imread(png))

            # Episode end
            if done or trunc:
                self.reward_log.append({"step": step, "return": ep_ret})
                print(f"[Episode] step={step} return={ep_ret:.1f} len={ep_len}")
                ep_ret, ep_len = 0.0, 0
                obs, _ = self.env.reset()

        self.writer.close()
        self.save_training_curve()
        self.plot_loss_curves()
        self.plot_entropy_trend()
        self.plot_gmm_evolution()
        self.plot_alpha_beta_dynamics()
        self.plot_q_value_trend()
        self.plot_return_distribution()
        self.make_mu_drift_gif()
        print("✅ Training finished.")

    # ---------------- 2D render for sanity check ----------------

    @torch.no_grad()
    def save_dual_state_frame(self, step: int, include_tokens: bool=False):
        cfg = self.cfg
        K = cfg.k_pairs

        # ===== 전차원 μ_bias를 PCA로 2D 축소 =====
        mu_full = self.policy.mu_bias.detach().cpu().numpy()  # [K, A]
        pca = PCA(n_components=2)
        mu2d = pca.fit_transform(mu_full)  # [K, 2]
        sigma2d = self.policy.pair_sigma_2d.detach().cpu().numpy()  # [K,2]
        alpha = torch.sigmoid(self.policy.alpha_offset).detach().cpu().numpy()

        # grid for density
        x = np.linspace(mu2d[:,0].min()-2, mu2d[:,0].max()+2, 260)
        y = np.linspace(mu2d[:,1].min()-2, mu2d[:,1].max()+2, 260)
        X, Y = np.meshgrid(x, y)
        Zp = np.zeros_like(X)
        Zn = np.zeros_like(X)

        # 각 mixture component를 2D Gaussian으로 표시
        for k in range(K):
            mx, my = mu2d[k]
            sx, sy = max(0.1, float(sigma2d[k,0])), max(0.1, float(sigma2d[k,1]))
            G = np.exp(-((X-mx)**2/(2*sx**2) + (Y-my)**2/(2*sy**2))) / (2*np.pi*sx*sy)
            Zp += alpha[k]*G
            Zn += (1.0 - alpha[k])*G

        # 정규화
        if Zp.max() > 0: Zp /= Zp.max()
        if Zn.max() > 0: Zn /= Zn.max()

        # ===== 3D Plot =====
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

        if include_tokens:
            print("📊 initial PCA frame saved:", out)
        else:
            print(f"🧩 saved PCA frame: step {step}")
        return out
    # ---------------- Reward curve ----------------
    def save_training_curve(self):
        if len(self.reward_log) == 0:
            print("⚠️ No rewards to plot")
            return

        steps = np.array([r["step"] for r in self.reward_log])
        rewards = np.array([r["return"] for r in self.reward_log])
        mean = rewards
        std = np.std(rewards)
        ci95 = 1.96 * std / max(1, np.sqrt(len(rewards)))

        plt.figure(figsize=(8, 5))
        plt.plot(steps / 1e6, mean, lw=2, label=f"{self.cfg.env_name}")
        plt.fill_between(steps / 1e6, mean - ci95, mean + ci95, alpha=0.3)
        plt.xlabel("Steps (×1e6)")
        plt.ylabel("Return")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        out = os.path.join(self.run_dir, f"training_curve_{self.cfg.env_name}.png")
        plt.savefig(out, dpi=200)
        plt.close()
        print(f"📊 Saved curve → {out}")

    
    def close(self):
        """자원 정리용 (writer, env 등)"""
        try:
            self.writer.close()
        except Exception:
            pass
        try:
            self.env.close()
        except Exception:
            pass
        print("🧹 Trainer closed.")
    
    def plot_loss_curves(self):
        """Policy, Q, Alpha 손실 시각화 (논문 Appendix용)"""
        loss_dir = os.path.join(self.run_dir, "diagnostics")
        os.makedirs(loss_dir, exist_ok=True)
        losses = {"step": [], "q_loss": [], "policy_loss": [], "alpha": []}

        for i, log in enumerate(self.train_log[-1000:]):  # 최근 1000 step만
            if "q_loss" in log:
                losses["step"].append(i)
                losses["q_loss"].append(log["q_loss"])
                losses["policy_loss"].append(log["policy_loss"])
                losses["alpha"].append(log["alpha"])

        plt.figure(figsize=(10, 5))
        plt.plot(losses["step"], losses["q_loss"], label="Q Loss", alpha=0.7)
        plt.plot(losses["step"], losses["policy_loss"], label="Policy Loss", alpha=0.7)
        plt.plot(losses["step"], losses["alpha"], label="Alpha (temperature)", alpha=0.7)
        plt.xlabel("Training Steps")
        plt.ylabel("Loss / Alpha")
        plt.title(f"Loss Stability — {self.cfg.env_name}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        out = os.path.join(loss_dir, f"loss_curve_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"📈 Saved loss curve → {out}")
 

        
        
    @torch.no_grad()
    def log_gmm_distribution(self, step: int):
        """현재 GMM pair들의 μ, σ, α 상태를 로그로 저장하고 균등성 지표 계산."""
        cfg = self.cfg
        log_dir = os.path.join(self.run_dir, "gmm_logs")
        os.makedirs(log_dir, exist_ok=True)

        # 전차원 μ/σ/α 가져오기
        mu = self.policy.mu_bias.detach().cpu().numpy()            # (K, A)
        sigma = torch.exp(self.policy.logstd_bias).detach().cpu().numpy()  # (K, A)
        alpha = torch.sigmoid(self.policy.alpha_offset).detach().cpu().numpy()  # (K,)

        # --- 각 pair의 요약統계 ---
        mu_mean = mu.mean(axis=1)     # (K,)
        mu_std = mu.std(axis=1)       # (K,)
        sigma_mean = sigma.mean(axis=1)
        sigma_std = sigma.std(axis=1)

        # --- 균등성 지표 ---
        # 1) μ pairwise 거리분산 (μ가 고르게 퍼져있는지)
        dists = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=-1)
        mean_dist = np.mean(dists[np.triu_indices(len(mu), 1)])
        std_dist = np.std(dists[np.triu_indices(len(mu), 1)])
        # 2) α 엔트로피 (책임도가 균등할수록 높음)
        alpha_entropy = -np.sum(alpha * np.log(alpha + 1e-8)) / math.log(len(alpha))

        log_data = {
            "step": step,
            "mu_mean_avg": float(mu_mean.mean()),
            "mu_mean_std": float(mu_mean.std()),
            "sigma_mean_avg": float(sigma_mean.mean()),
            "sigma_mean_std": float(sigma_mean.std()),
            "alpha_mean": float(alpha.mean()),
            "alpha_std": float(alpha.std()),
            "pairwise_mean_dist": float(mean_dist),
            "pairwise_std_dist": float(std_dist),
            "alpha_entropy": float(alpha_entropy),
            "K": len(alpha),
        }

        # JSON 로그 누적 저장
        log_path = os.path.join(log_dir, "gmm_stats.json")
        prev = []
        if os.path.exists(log_path):
            try:
                with open(log_path, "r") as f:
                    prev = json.load(f)
            except Exception:
                prev = []
        prev.append(log_data)
        with open(log_path, "w") as f:
            json.dump(prev[-500:], f, indent=2)  # 최근 500개까지만 유지

        print(f"📊 [GMM Log] step={step} | μ̄={log_data['mu_mean_avg']:.3f} | σ̄={log_data['sigma_mean_avg']:.3f} | ᾱ={log_data['alpha_mean']:.3f} | dist_var={log_data['pairwise_std_dist']:.3f} | Hα={log_data['alpha_entropy']:.3f}")

    def plot_entropy_trend(self):
        entropy_dir = os.path.join(self.run_dir, "diagnostics")
        os.makedirs(entropy_dir, exist_ok=True)
        entropies = []

        for log in self.train_log:
            if "log_pi" in log:
                entropies.append(-log["log_pi"])  # -E[log π] ≈ entropy

        if len(entropies) < 10: return
        plt.figure(figsize=(8, 4))
        plt.plot(entropies, lw=1.5, color="#9467bd")
        plt.xlabel("Training Updates")
        plt.ylabel("Entropy (−E[log π(a|s)])")
        plt.title(f"Entropy Evolution — {self.cfg.env_name}")
        plt.grid(True, alpha=0.3)
        out = os.path.join(entropy_dir, f"entropy_trend_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"📊 Saved entropy trend → {out}")

    def plot_gmm_evolution(self):
        log_dir = os.path.join(self.run_dir, "gmm_logs")
        log_path = os.path.join(log_dir, "gmm_stats.json")
        if not os.path.exists(log_path): return

        with open(log_path, "r") as f:
            logs = json.load(f)
        steps = [d["step"] for d in logs]
        alpha_entropy = [d["alpha_entropy"] for d in logs]
        mean_dist = [d["pairwise_mean_dist"] for d in logs]
        sigma_mean = [d["sigma_mean_avg"] for d in logs]

        plt.figure(figsize=(9, 5))
        plt.plot(steps, alpha_entropy, label="α Entropy", lw=2)
        plt.plot(steps, mean_dist, label="μ Pairwise Dist", lw=2)
        plt.plot(steps, sigma_mean, label="σ Mean", lw=2)
        plt.xlabel("Steps")
        plt.ylabel("Metric Value")
        plt.title(f"GMM Structural Evolution — {self.cfg.env_name}")
        plt.legend(); plt.grid(True, alpha=0.3)
        out = os.path.join(log_dir, f"gmm_evolution_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"🧮 Saved GMM evolution plot → {out}")

    def plot_alpha_beta_dynamics(self):
        log_dir = os.path.join(self.run_dir, "gmm_logs")
        log_path = os.path.join(log_dir, "gmm_stats.json")
        if not os.path.exists(log_path): return
        with open(log_path, "r") as f:
            logs = json.load(f)

        steps = [d["step"] for d in logs]
        alpha_mean = [d["alpha_mean"] for d in logs]
        alpha_std = [d["alpha_std"] for d in logs]

        plt.figure(figsize=(8, 4))
        plt.plot(steps, alpha_mean, label="Mean(α)", lw=2, color="#1f77b4")
        plt.fill_between(steps, np.array(alpha_mean)-np.array(alpha_std),
                        np.array(alpha_mean)+np.array(alpha_std), alpha=0.3)
        plt.xlabel("Steps")
        plt.ylabel("Responsibility α")
        plt.title(f"α Responsibility Trend — {self.cfg.env_name}")
        plt.grid(True, alpha=0.3)
        out = os.path.join(log_dir, f"alpha_beta_dynamics_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"📉 Saved α dynamics → {out}")


    def plot_q_value_trend(self):
        """Q-value 평균 변화 추적 (critic 안정성)"""
        if len(self.train_log) == 0: return
        q_values = [log["q_loss"] for log in self.train_log if "q_loss" in log]
        if len(q_values) < 5: return
        plt.figure(figsize=(8,4))
        plt.plot(q_values, lw=1.5, color="#d62728")
        plt.xlabel("Updates")
        plt.ylabel("Q Loss")
        plt.title(f"Q-value Stability — {self.cfg.env_name}")
        plt.grid(True, alpha=0.3)
        out = os.path.join(self.run_dir, f"q_value_trend_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"📊 Saved Q-value trend → {out}")
            
            
    def make_mu_drift_gif(self):
        from PIL import Image
        frame_files = sorted([f for f in os.listdir(self.fig_dir) if f.startswith("pca_mu_")])
        imgs = [Image.open(os.path.join(self.fig_dir, f)) for f in frame_files]
        out_path = os.path.join(self.fig_dir, f"pca_mu_drift_{self.cfg.env_name}.gif")
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=200, loop=0)
        print(f"🎞️ Saved μ drift GIF → {out_path}")


    def plot_return_distribution(self):
        if len(self.reward_log) == 0: return
        returns = [r["return"] for r in self.reward_log[-200:]]  # 최근 200 에피소드
        plt.figure(figsize=(7,4))
        plt.hist(returns, bins=30, color="#ff7f0e", alpha=0.7)
        plt.xlabel("Episode Return")
        plt.ylabel("Frequency")
        plt.title(f"Return Distribution (Last 200 Episodes) — {self.cfg.env_name}")
        plt.grid(True, alpha=0.3)
        out = os.path.join(self.run_dir, f"return_hist_{self.cfg.env_name}.png")
        plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
        print(f"📈 Saved return distribution → {out}")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    # MuJoCo environments
    envs = ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"]

    # 각 환경별 학습 스텝 수 설정 (논문 Figure 3 기준)
    max_steps_by_env = {
        "Hopper-v4":      1_500_000,   # 빠르게 수렴
        "HalfCheetah-v4": 1_500_000,   # 빠르게 수렴
        "Walker2d-v4":    4_000_000,   # 중간 난이도
        "Ant-v4":         3_000_000,   # 복잡한 다리 제어
        "Humanoid-v4":    5_000_000,   # 가장 난이도 높음
    }

    # 여러 seed로 반복 실행 (논문 기준 5회)
    seeds = [0, 1, 2, 3, 4]

    all_results = {env: [] for env in envs}

    for env in envs:
        for seed in seeds:
            # 환경별 max_steps 적용
            cfg = CFG(
                env_name=env,
                max_steps=max_steps_by_env[env],
                run_name=f"{env}_SignedGMM_SAC_v7_seed{seed}",
                seed=seed
            )
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            print(f"\n🚀 Training start: {env} (seed={seed}, max_steps={cfg.max_steps:,})")
            tr = Trainer(cfg)
            tr.train()
            tr.close()

            # 결과 저장
            steps = np.array([r["step"] for r in tr.reward_log])
            returns = np.array([r["return"] for r in tr.reward_log])
            all_results[env].append((steps, returns))

    # ---------------- Plot: mean ±95% CI benchmark ----------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]

    for i, env in enumerate(envs):
        ax = axes[i]
        runs = all_results[env]
        if len(runs) == 0:
            ax.set_visible(False)
            continue

        # 공통 스텝 범위 생성
        max_step = max_steps_by_env[env]
        x_common = np.linspace(0, max_step, 100)
        interpolated = []

        # 각 seed 결과를 공통 x축으로 보간
        for steps, returns in runs:
            interp = np.interp(x_common, steps, returns)
            interpolated.append(interp)
        interpolated = np.stack(interpolated, axis=0)

        # 평균, 표준편차, 95% 신뢰구간 계산
        mean = interpolated.mean(axis=0)
        std = interpolated.std(axis=0)
        ci95 = 1.96 * std / np.sqrt(len(runs))

        ax.plot(x_common / 1e6, mean, color=colors[i], lw=2, label=env)
        ax.fill_between(x_common / 1e6, mean - ci95, mean + ci95, color=colors[i], alpha=0.25)
        ax.set_title(env, fontsize=12)
        ax.set_xlabel("Steps (×1e6)")
        ax.set_ylabel("Return")
        ax.grid(True, alpha=0.3)
        ax.legend()

    # 빈 subplot 제거 (6개 중 마지막 비움)
    for j in range(len(envs), len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Signed-GMM SAC — MuJoCo Benchmark (mean ±95% CI over 5 seeds)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs("./runs", exist_ok=True)
    out_path = "./runs/mujoco_benchmark_5seeds.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\n✅ Saved 5-seed benchmark figure → {out_path}")


if __name__ == "__main__":
    main()