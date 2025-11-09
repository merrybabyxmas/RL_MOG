# ============================================================
# 🔬 Signed Mixture GMM Reward-Driven Update Visualization
# ============================================================
import os, math, numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(42)

# ============================================================
# Config
# ============================================================
K = 9                    # 3x3 GMM grid
side = int(math.sqrt(K))
sigma = 1              # fixed variance
beta_mu = 1            # μ update speed
beta_alpha = 1         # α update speed

# reward “landscape”: simple 2D gaussian rewards
reward_pos_center = np.array([+2.0, +2.0])
reward_neg_center = np.array([-2.0, -2.0])

# ============================================================
# Initialization (μ grid & α=0.5)
# ============================================================
coords = np.linspace(-4.0, 4.0, side)
mu = np.stack(np.meshgrid(coords, coords), -1).reshape(-1, 2)
alpha = np.ones(K) * 0.5  # 0.5 means pos/neg equal responsibility

def gaussian_pdf(X, Y, mx, my, s):
    return np.exp(-((X - mx)**2 + (Y - my)**2) / (2*s**2)) / (2*np.pi*s*s)

def make_signed_surface(mu, alpha, sigma):
    x = np.linspace(-6, 6, 300)
    y = np.linspace(-6, 6, 300)
    X, Y = np.meshgrid(x, y)
    Z_pos = np.zeros_like(X)
    Z_neg = np.zeros_like(X)
    for k in range(K):
        pdf = gaussian_pdf(X, Y, mu[k,0], mu[k,1], sigma)
        Z_pos += alpha[k] * pdf
        Z_neg += (1 - alpha[k]) * pdf
    return X, Y, Z_pos, Z_neg

# ============================================================
# Reward-driven update
# ============================================================
def reward_grad(mu, reward_center, reward_sign=+1):
    """Return reward signal gradient for each μ component."""
    grad = (reward_center - mu) * reward_sign
    dist = np.linalg.norm(reward_center - mu, axis=1, keepdims=True)
    scale = np.exp(-dist**2 / 8.0)
    return grad * scale  # closer components move more

def update_signed_gmm(mu, alpha, reward_center, reward_sign):
    """Apply reward update rule."""
    grad_mu = reward_grad(mu, reward_center, reward_sign)
    mu = mu + beta_mu * grad_mu          # move toward reward center
    alpha = np.clip(alpha + beta_alpha * reward_sign * np.exp(-np.sum((mu-reward_center)**2, axis=1)/4.0), 0.0, 1.0)
    return mu, alpha

# ============================================================
# Visualization function
# ============================================================
def visualize_signed_density(mu, alpha, step, title):
    X, Y, Zp, Zn = make_signed_surface(mu, alpha, sigma)
    Zp /= Zp.max(); Zn /= Zn.max()
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y,  Zp, cmap='Reds',  alpha=0.65)
    ax.plot_surface(X, Y, -Zn, cmap='Blues', alpha=0.65)
    ax.scatter(mu[:,0], mu[:,1], np.zeros(K), c='k', marker='x', s=50)
    ax.set_title(f"{title} — step {step}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("density (+red / −blue)")
    ax.set_zlim(-1, 1)
    plt.tight_layout()
    plt.savefig(f"signed_gmm_step{step:02d}.png", dpi=220)
    plt.close()
    print(f"✅ Saved signed GMM step {step}: {title}")

# ============================================================
# 1️⃣ Initial
# ============================================================
visualize_signed_density(mu, alpha, 0, "Initial Signed GMM (α≈0.5)")

# ============================================================
# 2️⃣ Positive Reward Step
# ============================================================
mu, alpha = update_signed_gmm(mu, alpha, reward_pos_center, reward_sign=+1)
visualize_signed_density(mu, alpha, 1, "After Positive Reward (+)")

# ============================================================
# 3️⃣ Negative Reward Step
# ============================================================
mu, alpha = update_signed_gmm(mu, alpha, reward_neg_center, reward_sign=-1)
visualize_signed_density(mu, alpha, 2, "After Negative Reward (−)")

# ============================================================
# 4️⃣ Neutral Step (no reward)
# ============================================================
# add a decay to stabilize around α=0.5 again
alpha = 0.5 + (alpha - 0.5) * 0.95
visualize_signed_density(mu, alpha, 3, "Neutral (no reward decay)")
