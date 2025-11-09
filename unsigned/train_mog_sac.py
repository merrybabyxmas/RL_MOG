# ============================================================
# 📦 MoG-SAC (Mixture-of-Gaussians Policy for Fast Exploration)
#   - 일반 Gaussian K개로 구성된 GMM 정책
#   - W(softmax)로 컴포넌트 선택 + 재파라미터화 샘플링
#   - Policy loss + {W-Entropy, Between-Group Repulsion, Within-Entropy}
#   - 싱글 GPU, MuJoCo 전용 (Humanoid-v4 기본)
# ============================================================

import os, math, json, copy, random, time, csv, multiprocessing as mp
from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
os.environ["MUJOCO_GL"] = "egl"


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
@dataclass
class CFG:
    env_name: str = "Humanoid-v4"

    # Net / MoG
    d_model: int = 512
    n_layers: int = 2
    n_dists: int = 12          # mixture component 개수(K)
    obs_dim: int = 376         # env로 갱신됨
    act_dim: int = 17          # env로 갱신됨
    hidden: int = 256

    # SAC
    batch_size: int = 512
    lr_actor: float = 1e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    temperature_init: float = 0.2

    # Schedules (초반 탐험 유지 → 점감)
    w_entropy_warm: int = 200_000        # steps
    between_warm: int   = 200_000
    within_warm: int    = 200_000
    lambda_w_entropy: float = 0.10       # 초반 계수(엔트로피 ↑)
    lambda_between: float  = 0.20        # 초반 계수(μ 분산 ↑)
    lambda_within: float   = 0.05        # 초반 계수(σ 엔트로피 ↑)
    between_tau: float     = 4.0         # repulsion 커널 폭(작을수록 강한 밀어냄)
    sigma_target: float    = 0.8         # 초반에 유지하고 싶은 σ(스칼라; 전차원 동일)
    sigma_min: float       = 0.05
    sigma_max: float       = 3.0

    # Replay / Train loop
    buffer_size: int = 1_000_000
    max_steps: int = 1_500_000
    start_steps: int = 20_000
    update_after: int = 20_000
    update_every: int = 100
    eval_interval: int = 10_000

    # Device / IO
    device: str = "cuda:1" if torch.cuda.is_available() else "cpu"
    save_dir: str = "./runs/mog_sac_v1"
    run_name: str = "Humanoid_MoG_SAC_v1"
    seed: int = 42

    # Eval / Video
    eval_episodes: int = 3
    video_fps: int = 20
    half_res_video: bool = True


# ------------------------------------------------------------
# Small MLP blocks
# ------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, n_layers=2):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------
# Policy: Mixture of Gaussians
#   - per-state μ_k(s), logσ_k(s), w_logit_k(s)
#   - 전역 μ_bias_k, logσ_bias_k로 중심/스케일을 살짝 보정
#   - W = softmax(w_logit)
# ------------------------------------------------------------
class MoGPolicy(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        A, K, H = cfg.act_dim, cfg.n_dists, cfg.hidden
        self.backbone = MLP(cfg.obs_dim, H, hidden=cfg.hidden, n_layers=cfg.n_layers)

        # 한 컴포넌트가 내는 파라미터 수: μ(A) + logσ(A) + weight(1)
        self.head = nn.Linear(H, K * (2*A + 1))

        # 전역 bias(탐험 다양성 유지 및 between-term 기준점으로 사용)
        self.mu_bias = nn.Parameter(torch.zeros(K, A))
        self.logstd_bias = nn.Parameter(torch.zeros(K, A))

        self._init_params()

    def _init_params(self):
        # W 균등 초기화: head 마지막 bias를 0으로 두면 softmax ≈ uniform
        nn.init.zeros_(self.head.bias)
        nn.init.orthogonal_(self.head.weight, gain=0.5)

        # μ_bias를 (-2~2) 선형분할로 초기 배치 → between-term 작동에 유리
        K, A = self.cfg.n_dists, self.cfg.act_dim
        grid = torch.linspace(-2, 2, K).unsqueeze(1).expand(K, A)
        with torch.no_grad():
            self.mu_bias.copy_(grid)
            self.logstd_bias.zero_()

    def forward(self, state):
        """
        state: (B, obs)
        return: mu(B,K,A), log_std(B,K,A), w_logit(B,K), W(B,K,softmax)
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        h = self.backbone(state)                           # (B,H)
        raw = self.head(h).view(state.size(0), self.cfg.n_dists, -1)  # (B,K,2A+1)
        A = self.cfg.act_dim
        mu = raw[..., :A] + self.mu_bias.unsqueeze(0)      # (B,K,A)
        log_std = torch.clamp(raw[..., A:2*A] + self.logstd_bias.unsqueeze(0), 
                              math.log(self.cfg.sigma_min), math.log(self.cfg.sigma_max))
        w_logit = raw[..., 2*A]                            # (B,K)
        W = F.softmax(w_logit, dim=-1)                     # (B,K)  (균등 초기화)
        return mu, log_std, w_logit, W

    @staticmethod
    def atanh(x, eps=1e-6):
        x = x.clamp(-1 + eps, 1 - eps)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def gaussian_log_prob(self, x_pre, mu, log_std):
        # x_pre: (B,A), mu/log_std: (B,K,A)
        var = torch.exp(2*log_std)
        log_norm = -0.5 * (math.log(2*math.pi) + 2*log_std)
        # 브로드캐스트: (B,K,A)
        lp = (log_norm - 0.5 * (x_pre.unsqueeze(1) - mu)**2 / var).sum(-1)  # (B,K)
        return lp

    def sample_action(self, state, deterministic=False):
        """
        Returns:
            a: (B,A) in [-1,1]
            log_pi: (B,)
            W: (B,K) (softmax weights)
        """
        mu, log_std, w_logit, W = self.forward(state)
        B, K, A = mu.shape

        if deterministic:
            # 가장 확률 높은 comp의 평균을 택해 tanh squash
            idx = torch.argmax(W, dim=-1)  # (B,)
            chosen_mu = mu[torch.arange(B, device=mu.device), idx, :]  # (B,A)
            return torch.tanh(chosen_mu), torch.zeros(B, device=mu.device), W

        # ---- Gumbel-Softmax로 컴포넌트 one-hot 샘플 (Straight-Through) ----
        g = -torch.log(-torch.log(torch.rand_like(W) + 1e-8) + 1e-8)
        logits = torch.log(W + 1e-8) + g
        hard_idx = torch.argmax(logits, dim=-1)                # (B,)
        onehot_hard = F.one_hot(hard_idx, num_classes=K).float()
        onehot_soft = F.softmax(logits, dim=-1)                # ST gradient용
        onehot = onehot_hard + (onehot_soft - onehot_soft.detach())

        eps = torch.randn(B, K, A, device=mu.device)
        x_pre_all = mu + torch.exp(log_std) * eps              # (B,K,A)
        x_pre = torch.einsum("bk,bka->ba", onehot, x_pre_all)  # (B,A)
        a = torch.tanh(x_pre)

        # 혼합 로그확률 (tanh 보정 포함)
        comp_logp = self.gaussian_log_prob(x_pre, mu, log_std)     # (B,K)
        mix_logp = torch.log(torch.sum(W * torch.exp(comp_logp), dim=-1) + 1e-12)  # (B,)
        tanh_correction = torch.sum(torch.log(1 - a*a + 1e-12), dim=-1)            # (B,)
        log_pi = mix_logp - tanh_correction
        return a, log_pi, W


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
    def forward(self, s, a): return self.net(torch.cat([s, a], dim=-1))

class Critic(nn.Module):
    def __init__(self, sdim, adim, h=256):
        super().__init__()
        self.q1, self.q2 = QNet(sdim, adim, h), QNet(sdim, adim, h)
    def forward(self, s, a): return self.q1(s, a), self.q2(s, a)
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
        self.obs[self.ptr], self.acts[self.ptr], self.rews[self.ptr] = s, a, r
        self.obs2[self.ptr], self.done[self.ptr] = s2, d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    def sample_batch(self, bs):
        idx = np.random.randint(0, self.size, size=bs)
        batch = dict(obs=self.obs[idx], obs2=self.obs2[idx], acts=self.acts[idx],
                     rews=self.rews[idx], done=self.done[idx])
        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}


# ------------------------------------------------------------
# Helpers (Schedules & Regularizers)
# ------------------------------------------------------------
def cosine_decay_lambda(step, warm_steps, init_val):
    if warm_steps <= 0: 
        return 0.0
    x = min(1.0, step / warm_steps)
    return init_val * 0.5 * (1 + math.cos(math.pi * x))  # 1→0 부드럽게 감소

def between_repulsion(mu_bias: torch.Tensor, tau: float) -> torch.Tensor:
    """
    μ_bias(K,A) 사이의 repulsive kernel 합.
    값이 클수록 '가까이 모여있다' → 우리는 이 값을 최소화하고 싶음(=멀어지게).
    커널: exp(-||μ_i-μ_j||^2 / tau^2)
    """
    K, A = mu_bias.shape
    if K <= 1:
        return torch.zeros((), device=mu_bias.device)
    dists = torch.cdist(mu_bias, mu_bias, p=2)  # (K,K)
    mask = 1 - torch.eye(K, device=mu_bias.device)
    kernel = torch.exp(-(dists**2) / (tau**2)) * mask
    # 평균값(자기 자신 제외)
    return kernel.sum() / (K*(K-1))

def within_entropy(log_std: torch.Tensor) -> torch.Tensor:
    """
    각 컴포넌트 σ의 엔트로피 ~ sum(log σ).
    엔트로피를 '키우고' 싶으니, 최적화 관점에선 -mean(sum logσ)을 더함.
    입력은 (B,K,A) 중 배치 평균으로 사용.
    """
    return - torch.mean(torch.sum(log_std, dim=-1))  # (B,K) → 평균 → 스칼라

def w_entropy(W: torch.Tensor) -> torch.Tensor:
    """
    W의 엔트로피를 '키우고' 싶음 → -mean(H(W))를 로스에 더함.
    """
    H = - torch.sum(W * torch.log(W + 1e-12), dim=-1)  # (B,)
    return - H.mean()


# ------------------------------------------------------------
# Trainer
# ------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.env = gym.make(cfg.env_name)
        self.env._max_episode_steps = 5000
        cfg.obs_dim = int(self.env.observation_space.shape[0])
        cfg.act_dim = int(self.env.action_space.shape[0])

        self.policy = MoGPolicy(cfg).to(cfg.device)
        self.critic = Critic(cfg.obs_dim, cfg.act_dim, cfg.hidden).to(cfg.device)
        self.target = copy.deepcopy(self.critic)
        self.buffer = ReplayBuffer(cfg.obs_dim, cfg.act_dim, cfg.buffer_size, cfg.device)

        self.opt_actor = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(math.log(cfg.temperature_init), device=cfg.device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        self.target_entropy = -float(cfg.act_dim)

        # IO
        self.run_dir = os.path.join(cfg.save_dir, cfg.run_name)
        self.fig_dir = os.path.join(self.run_dir, "figs")
        os.makedirs(self.fig_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        self.train_log = []
        self.eval_log = []
        self.best_eval = -1e9

    # ---------- Core SAC updates with new regularizers ----------
    def _update_sac(self, batch, step):
        cfg = self.cfg
        s, a, r, sn, d = batch["obs"], batch["acts"], batch["rews"], batch["obs2"], batch["done"]

        # ----- Critic -----
        q1, q2 = self.critic(s, a)
        with torch.no_grad():
            a2, logp2, _ = self.policy.sample_action(sn)
            tq1, tq2 = self.target(sn, a2)
            q_target = torch.min(tq1, tq2) - self.log_alpha.exp() * logp2.unsqueeze(-1)
            y = r.unsqueeze(-1) + cfg.gamma * (1 - d.unsqueeze(-1)) * q_target
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True); critic_loss.backward(); self.opt_critic.step()

        # ----- Actor -----
        a_pi, log_pi, W = self.policy.sample_action(s)
        q1_pi, q2_pi = self.critic(s, a_pi)
        q_pi = torch.min(q1_pi, q2_pi).squeeze(-1)
        base_policy = (self.log_alpha.exp() * log_pi - q_pi).mean()  # 표준 SAC policy loss

        # 추가 정규화 항 (스케줄 가중치)
        lw = cosine_decay_lambda(step, cfg.w_entropy_warm, cfg.lambda_w_entropy)
        lb = cosine_decay_lambda(step, cfg.between_warm,   cfg.lambda_between)
        li = cosine_decay_lambda(step, cfg.within_warm,    cfg.lambda_within)

        # 1) W 엔트로피(초반 유지)
        loss_w = w_entropy(W)                 # = -H(W)
        # 2) μ 간 repulsion (전역 μ_bias 기준)
        loss_between = between_repulsion(self.policy.mu_bias, cfg.between_tau)
        # 3) σ 엔트로피(초반 유지): -sum(log σ)
        #    (너가 원하면 'σ_target보다 작으면 페널티' 형식으로 바꿀 수도 있음)
        with torch.no_grad():
            mu, log_std, *_ = self.policy.forward(s)
        loss_within = within_entropy(log_std)

        policy_loss = base_policy + lw * loss_w + lb * loss_between + li * loss_within

        self.opt_actor.zero_grad(set_to_none=True); policy_loss.backward(); self.opt_actor.step()

        # ----- Alpha -----
        alpha_loss = -(self.log_alpha * (log_pi.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True); alpha_loss.backward(); self.opt_alpha.step()

        # ----- Soft update -----
        self.critic.soft_update(self.target, cfg.tau)

        # Log (간단)
        self.train_log.append({
            "step": int(step),
            "q_loss": float(critic_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "alpha": float(self.log_alpha.exp().item()),
            "w_lambda": float(lw),
            "between_lambda": float(lb),
            "within_lambda": float(li),
            "w_entropy_neg": float(loss_w.item()),
            "between_repulsion": float(loss_between.item()),
            "within_entropy_neg": float(loss_within.item()),
            "log_pi": float(log_pi.mean().item())
        })
        if step % 1000 == 0:
            with open(os.path.join(self.run_dir, "train_log.json"), "w") as f:
                json.dump(self.train_log[-2000:], f, indent=2)



        if step % 1000 == 0:
            os.makedirs("./results", exist_ok=True)
            csv_path = f"./results/loss_{cfg.env_name}_seed{cfg.seed}.csv"
            header = ["step", "critic_loss", "policy_loss", "alpha_loss",
                    "loss_w", "loss_between", "loss_within"]
            loss_record = {
                "step": int(step),
                "critic_loss": float(critic_loss.item()),
                "policy_loss": float(policy_loss.item()),
                "alpha_loss": float(alpha_loss.item()),
                "loss_w": float(loss_w.item()),
                "loss_between": float(loss_between.item()),
                "loss_within": float(loss_within.item()),
            }

            write_header = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=header)
                if write_header:
                    writer.writeheader()
                writer.writerow(loss_record)

    # ---------- Evaluate ----------
    @torch.no_grad()
    def evaluate(self, step=None, record_video=True):
        cfg = self.cfg
        returns = []
        for ep in range(cfg.eval_episodes):
            env = gym.make(cfg.env_name, render_mode="rgb_array" if record_video else None)
            obs, _ = env.reset(seed=cfg.seed)
            done, trunc, total = False, False, 0.0
            frames = []
            while not (done or trunc):
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                a, _, _ = self.policy.sample_action(s, deterministic=True)
                a = a[0].cpu().numpy()
                obs, r, done, trunc, _ = env.step(a)
                total += r
                if record_video:
                    frame = env.render()
                    if cfg.half_res_video: frame = frame[::2, ::2]
                    frames.append(frame)
            returns.append(total)
            if record_video and step is not None:
                os.makedirs(os.path.join(self.run_dir, "videos"), exist_ok=True)
                imageio.mimsave(os.path.join(self.run_dir, "videos", f"eval_{step}_ep{ep}.mp4"),
                                frames, fps=cfg.video_fps)
            env.close()
        avg, std = float(np.mean(returns)), float(np.std(returns))
        self.eval_log.append({"step": step if step is not None else -1, "avg": avg, "std": std})
        with open(os.path.join(self.run_dir, "eval_log.json"), "w") as f:
            json.dump(self.eval_log, f, indent=2)
        if avg > self.best_eval:
            self.best_eval = avg
            torch.save(self.policy.state_dict(), os.path.join(self.run_dir, "best_policy.pt"))
        print(f"[EVAL] step={step} avg={avg:.1f} ± {std:.1f}")
        return avg

    # ---------- Train loop ----------
    def train(self):
        cfg = self.cfg
        os.makedirs(self.run_dir, exist_ok=True)
        obs, _ = self.env.reset(seed=cfg.seed)
        ep_ret, ep_len = 0.0, 0

        for step in range(1, cfg.max_steps + 1):
            if step < cfg.start_steps:
                act = self.env.action_space.sample()
            else:
                s = torch.tensor(obs, dtype=torch.float32, device=cfg.device).unsqueeze(0)
                a, _, _ = self.policy.sample_action(s)
                act = a[0].detach().cpu().numpy()

            nobs, rew, done, trunc, _ = self.env.step(act)
            self.buffer.store(obs, act, rew, nobs, float(done or trunc))
            obs = nobs; ep_ret += rew; ep_len += 1

            if step >= cfg.update_after and step % cfg.update_every == 0:
                for _ in range(cfg.update_every):
                    batch = self.buffer.sample_batch(cfg.batch_size)
                    self._update_sac(batch, step)

            if step % cfg.eval_interval == 0:
                self.evaluate(step, record_video=False)

            if done or trunc:
                print(f"[Episode] step={step} return={ep_ret:.1f} len={ep_len}")
                ep_ret, ep_len = 0.0, 0
                obs, _ = self.env.reset()


# ------------------------------------------------------------
# Multi-env benchmark runner
# ------------------------------------------------------------
def run_single(env, seed, gpu_id=0):
    cfg=CFG(env_name=env, seed=seed, device=f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    trainer=Trainer(cfg)
    trainer.train()
    return env,seed



# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    envs=["Hopper-v4","HalfCheetah-v4","Walker2d-v4","Ant-v4","Humanoid-v4"]
    seeds=[10,20,30,40,50]
    gpu_id=0
    pool=mp.Pool(processes=len(seeds))
    for env in envs:
        print(f"\n🚀 Start {env} benchmark with 5 seeds")
        tasks=[pool.apply_async(run_single,(env,seed,gpu_id)) for seed in seeds]
        [t.get() for t in tasks]
    pool.close(); pool.join()

    # ---- Plot aggregated results ----
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,5,figsize=(16,3.5))
    for i,env in enumerate(envs):
        ax=axes[i]; curves=[]
        for seed in seeds:
            path=f"./results/{env}_seed{seed}.csv"
            if not os.path.exists(path): continue
            df=pd.read_csv(path); curves.append(df["return"].values)
        if not curves: ax.set_visible(False); continue
        minlen=min(len(c) for c in curves); data=np.array([c[:minlen] for c in curves])
        steps=np.arange(minlen)/1e3
        mean=data.mean(0); ci=stats.sem(data,axis=0)*1.96
        ax.plot(steps,mean,color="#1f77b4",lw=2,label="MoG-SAC")
        ax.fill_between(steps,mean-ci,mean+ci,color="#1f77b4",alpha=0.25)
        ax.set_title(env); ax.grid(alpha=0.3)
        if i==0: ax.set_ylabel("Return")
        ax.set_xlabel("Episode (×1e3)"); ax.legend(loc="lower right")
    plt.suptitle("MoG-SAC Benchmark (5 seeds, 95% CI)",fontsize=13,y=1.02)
    plt.tight_layout(rect=[0,0,1,0.97])
    os.makedirs("./results",exist_ok=True)
    plt.savefig("./results/mog_sac_benchmark_plot.png",dpi=300)
    plt.close()
    print("📊 Saved → ./results/mog_sac_benchmark_plot.png")


if __name__=="__main__":
    mp.set_start_method("spawn",force=True)
    main()
