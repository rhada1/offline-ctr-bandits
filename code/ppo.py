"""
================================================================
OFFLINE REINFORCEMENT LEARNING - PPO (Version Off-Policy Correcte)
================================================================

- Bandit contextuel offline (Avazu)
- Policy πθ(a|s) entraînée avec un objectif PPO "style"
  en utilisant les propensités μ(a|s) (logging policy) :

      r = πθ(a|s) / μ(a|s)

- Evaluation par IPS / WIS / ESS
================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ================================================================
# CONFIGURATION
# ================================================================

DATA_PATH = r"data\processed\propensity.csv"
RESULTS_DIR = r"ResultsPPO"
os.makedirs(RESULTS_DIR, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Data config
MAX_SAMPLES = 200_000
TEST_SIZE = 0.2
RANDOM_SEED = 42

# RL / PPO config
BATCH_SIZE = 2048
EPOCHS = 20
LR = 3e-5
MAX_IMPORTANCE_WEIGHT = 20.0  # clamp de sécurité

CLIP_EPS = 0.1
VALUE_COEF = 1.0
ENTROPY_COEF = 0.1
PPO_EPOCHS = 3   # nombre de passes PPO par batch

ACTION_COL = "banner_pos"
REWARD_COL = "click"
PROP_COL = "propensity"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🖥️  Device: {DEVICE}")
print(f"🎯 Algorithm: PPO Off-Policy (propensity-corrected)")

# ================================================================
# DATASET
# ================================================================

class BanditDataset(Dataset):
    """Dataset pour offline bandit learning"""
    def __init__(self, df, state_cols, action_col, reward_col, prop_col):
        self.X = df[state_cols].values.astype(np.float32)
        self.a_log = df[action_col].values.astype(np.int64)
        self.r = df[reward_col].values.astype(np.float32)
        self.p_log = df[prop_col].values.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.a_log[idx],
            self.r[idx],
            self.p_log[idx],
        )

# ================================================================
# RÉSEAUX
# ================================================================

class ActorNetwork(nn.Module):
    """Policy network avec régularisation et init conservative"""
    def __init__(self, in_dim, n_actions, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.action_head = nn.Linear(128, n_actions)

        # Initialisation conservative
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.constant_(self.action_head.bias, 0.0)

    def forward(self, x):
        x = self.net(x)
        logits = self.action_head(x)
        return torch.softmax(logits, dim=-1)

    def get_action_log_probs(self, x, actions=None):
        x = self.net(x)
        logits = self.action_head(x)

        # Légère "température" pour éviter une politique trop pointue
        logits = logits / 1.1

        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if actions is None:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_probs, entropy, probs


class CriticNetwork(nn.Module):
    """Value network"""
    def __init__(self, in_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# ================================================================
# PPO STEP OFF-POLICY (UTILISE μ = PROPENSITY)
# ================================================================

def ppo_step_offpolicy(actor_net,
                       critic_net,
                       opt_actor,
                       opt_critic,
                       X,
                       a_log,
                       r,
                       p_log,
                       clip_eps=CLIP_EPS,
                       value_coef=VALUE_COEF,
                       entropy_coef=ENTROPY_COEF,
                       max_iw=MAX_IMPORTANCE_WEIGHT):
    """
    PPO-style off-policy update avec ratio πθ/μ :
        ratio = πθ(a|s) / μ(a|s)

    - μ(a|s) = propensité historique (p_log)
    - Bandit : return = reward
    """

    X = X.to(DEVICE)
    a_log = a_log.to(DEVICE)
    r = r.to(DEVICE)
    p_log = p_log.to(DEVICE)

    # Nouvelle policy
    _, new_log_probs, entropy, probs = actor_net.get_action_log_probs(X, a_log)
    new_values = critic_net(X)

    # Avantage (bandit) avec baseline critic
    with torch.no_grad():
        adv = r - new_values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    # ratio πθ / μ
    pi_a = torch.exp(new_log_probs)  # πθ(a|s)
    mu_a = p_log.clamp(min=1e-6)     # μ(a|s)
    ratio = (pi_a / mu_a).clamp(max=max_iw)

    # PPO surrogate
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = -torch.min(surr1, surr2).mean()

    # Value loss simple (bandit)
    value_loss = 0.5 * (new_values - r).pow(2).mean()

    # Entropy bonus (à minimiser → -entropy)
    entropy_loss = -entropy.mean()

    total_actor_loss = policy_loss + entropy_coef * entropy_loss
    total_critic_loss = value_coef * value_loss

    # Update actor
    opt_actor.zero_grad()
    total_actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor_net.parameters(), 0.5)
    opt_actor.step()

    # Update critic
    opt_critic.zero_grad()
    total_critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic_net.parameters(), 0.5)
    opt_critic.step()

    # Stats
    with torch.no_grad():
        # Approx KL entre πθ et μ sur les actions loggées
        log_mu = torch.log(mu_a)
        approx_kl = 0.5 * ((new_log_probs - log_mu) ** 2).mean()
        clip_frac = ((ratio < (1.0 - clip_eps)) | (ratio > (1.0 + clip_eps))).float().mean()
        avg_action_prob = pi_a.mean()
        max_action_prob = pi_a.max()

    return {
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy_loss": float(entropy_loss.item()),
        "approx_kl": float(approx_kl.item()),
        "clip_frac": float(clip_frac.item()),
        "avg_action_prob": float(avg_action_prob.item()),
        "max_action_prob": float(max_action_prob.item()),
    }

# ================================================================
# ÉVALUATION OFFLINE (IPS / WIS / ESS)
# ================================================================

@torch.no_grad()
def evaluate_policy_detailed(actor_net, loader, max_iw=MAX_IMPORTANCE_WEIGHT):
    actor_net.eval()
    all_rewards, all_weights, all_probs = [], [], []

    for X, a_log, r, p_log in loader:
        X = X.to(DEVICE)
        a_log = a_log.to(DEVICE)
        r = r.to(DEVICE)
        p_log = p_log.to(DEVICE)

        probs = actor_net(X)
        pi_a = probs.gather(1, a_log.view(-1, 1)).squeeze(1)

        w = (pi_a / p_log.clamp(min=1e-6)).clamp(max=max_iw)

        all_rewards.append(r.cpu())
        all_weights.append(w.cpu())
        all_probs.append(pi_a.cpu())

    rewards = torch.cat(all_rewards)
    weights = torch.cat(all_weights)
    probs = torch.cat(all_probs)

    ips = torch.mean(weights * rewards)
    sum_w = torch.sum(weights)
    if sum_w.item() > 0:
        wis = torch.sum(weights * rewards) / sum_w
    else:
        wis = torch.tensor(0.0)

    ess = (sum_w**2) / torch.sum(weights**2)

    return {
        "ips": float(ips.item()),
        "wis": float(wis.item()),
        "ess": float(ess.item()),
        "weight_mean": float(weights.mean().item()),
        "weight_std": float(weights.std().item()),
        "weight_max": float(weights.max().item()),
        "prob_mean": float(probs.mean().item()),
        "prob_std": float(probs.std().item()),
    }

# ================================================================
# TRAINING LOOP
# ================================================================

def main():
    print("\n" + "="*70)
    print("OFFLINE RL - PPO (Propensity-Corrected)")
    print("="*70)

    # ----- Chargement -----
    print(f"\n📂 Loading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"   Shape: {df.shape}")

    if len(df) > MAX_SAMPLES:
        df = df.sample(n=MAX_SAMPLES, random_state=RANDOM_SEED)
        print(f"   Subsampled to {MAX_SAMPLES:,}")

    # ----- Préprocessing -----
    df[PROP_COL] = df[PROP_COL].clip(lower=0.01, upper=1.0)

    state_cols = [c for c in df.columns if c not in [ACTION_COL, REWARD_COL, PROP_COL]]

    cat_cols = [c for c in state_cols if df[c].dtype == "object"]
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes

    df_train, df_val = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=df[ACTION_COL]
    )

    num_cols = [c for c in state_cols if c not in cat_cols]
    scaler = StandardScaler()
    df_train[num_cols] = scaler.fit_transform(df_train[num_cols])
    df_val[num_cols] = scaler.transform(df_val[num_cols])

    unique_actions = sorted(df[ACTION_COL].unique())
    action_to_idx = {a: i for i, a in enumerate(unique_actions)}
    df_train[ACTION_COL] = df_train[ACTION_COL].map(action_to_idx)
    df_val[ACTION_COL] = df_val[ACTION_COL].map(action_to_idx)

    n_actions = len(unique_actions)
    in_dim = len(state_cols)
    logging_ctr = df_val[REWARD_COL].mean()

    print(f"\n📊 Data Info:")
    print(f"   Train size: {len(df_train):,}")
    print(f"   Val size:   {len(df_val):,}")
    print(f"   State dim:  {in_dim}")
    print(f"   Actions:    {n_actions}")
    print(f"   Logging CTR (val): {logging_ctr:.6f}")

    # Datasets / loaders
    train_ds = BanditDataset(df_train, state_cols, ACTION_COL, REWARD_COL, PROP_COL)
    val_ds = BanditDataset(df_val, state_cols, ACTION_COL, REWARD_COL, PROP_COL)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Modèles + optimiseurs
    actor_net = ActorNetwork(in_dim, n_actions).to(DEVICE)
    critic_net = CriticNetwork(in_dim).to(DEVICE)

    opt_actor = torch.optim.Adam(actor_net.parameters(), lr=LR, weight_decay=1e-5)
    opt_critic = torch.optim.Adam(critic_net.parameters(), lr=LR, weight_decay=1e-5)

    # Historique
    history = {
        "epoch": [],
        "policy_loss": [], "value_loss": [], "entropy_loss": [],
        "approx_kl": [], "clip_frac": [],
        "ips": [], "wis": [], "ess": [],
        "wis_improvement": [],
        "weight_mean": [], "weight_std": [], "weight_max": [],
        "prob_mean": [], "prob_std": [],
    }

    print("\n" + "="*70)
    print("TRAINING (PPO Off-Policy)")
    print("="*70 + "\n")

    best_wis = -np.inf
    patience = 8
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        actor_net.train()
        critic_net.train()

        epoch_stats = {k: 0.0 for k in
                       ["policy_loss", "value_loss", "entropy_loss",
                        "approx_kl", "clip_frac", "avg_action_prob", "max_action_prob"]}
        n_batches = 0

        for X, a_log, r, p_log in train_loader:
            for _ in range(PPO_EPOCHS):
                stats = ppo_step_offpolicy(
                    actor_net, critic_net, opt_actor, opt_critic,
                    X, a_log, r, p_log
                )
                for k in epoch_stats:
                    if k in stats:
                        epoch_stats[k] += stats[k]
            n_batches += 1

        # moyennes
        for k in epoch_stats:
            epoch_stats[k] /= (n_batches * PPO_EPOCHS) if n_batches > 0 else 1.0

        # évaluation
        eval_metrics = evaluate_policy_detailed(actor_net, val_loader)
        wis_improvement = ((eval_metrics["wis"] - logging_ctr) / logging_ctr) * 100

        history["epoch"].append(epoch)
        for k in ["policy_loss", "value_loss", "entropy_loss", "approx_kl", "clip_frac"]:
            history[k].append(epoch_stats[k])
        for k in ["ips", "wis", "ess",
                  "weight_mean", "weight_std", "weight_max",
                  "prob_mean", "prob_std"]:
            history[k].append(eval_metrics[k])
        history["wis_improvement"].append(wis_improvement)

        # early stopping
        if eval_metrics["wis"] > best_wis and eval_metrics["ess"] > 10:
            best_wis = eval_metrics["wis"]
            patience_counter = 0
            torch.save(
                actor_net.state_dict(),
                os.path.join(RESULTS_DIR, f"ppo_policy_best_{TIMESTAMP}.pt")
            )
        else:
            patience_counter += 1

        verdict = "✅" if eval_metrics["wis"] > logging_ctr else "❌"
        print(f"[Epoch {epoch:2d}/{EPOCHS}] {verdict} | "
              f"WIS: {eval_metrics['wis']:.6f} ({wis_improvement:+.2f}%) | "
              f"ESS: {eval_metrics['ess']:.0f} | "
              f"KL≈{epoch_stats['approx_kl']:.4f} | Clip={epoch_stats['clip_frac']:.3f}")
        print(f"         Weights: mean={eval_metrics['weight_mean']:.3f}, "
              f"std={eval_metrics['weight_std']:.3f}, max={eval_metrics['weight_max']:.3f}")

        if patience_counter >= patience:
            print(f"\n⏹️  Early stopping at epoch {epoch}")
            break

    # ============================================================
    # VISUALISATIONS
    # ============================================================

    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70 + "\n")

    sns.set_style("darkgrid")
    fig = plt.figure(figsize=(18, 12))

    # Policy loss
    ax1 = plt.subplot(2, 4, 1)
    ax1.plot(history["epoch"], history["policy_loss"], marker='o')
    ax1.set_title("Policy Loss")
    ax1.set_xlabel("Epoch")

    # Value loss
    ax2 = plt.subplot(2, 4, 2)
    ax2.plot(history["epoch"], history["value_loss"], marker='o', color='green')
    ax2.set_title("Value Loss")
    ax2.set_xlabel("Epoch")

    # Entropy (négative dans entropy_loss)
    ax3 = plt.subplot(2, 4, 3)
    ax3.plot(history["epoch"], [-e for e in history["entropy_loss"]], marker='o', color='orange')
    ax3.set_title("Entropy")
    ax3.set_xlabel("Epoch")

    # KL & Clip fraction
    ax4 = plt.subplot(2, 4, 4)
    ax4.plot(history["epoch"], history["approx_kl"], marker='o', label="Approx KL")
    ax4.plot(history["epoch"], history["clip_frac"], marker='s', label="Clip fraction")
    ax4.set_title("KL & Clip")
    ax4.legend()

    # WIS improvement
    ax5 = plt.subplot(2, 4, 5)
    colors = ['green' if x > 0 else 'red' for x in history["wis_improvement"]]
    ax5.bar(history["epoch"], history["wis_improvement"], color=colors)
    ax5.axhline(y=0, color='black')
    ax5.set_title("WIS Improvement (%)")
    ax5.set_xlabel("Epoch")

    # IPS vs WIS
    ax6 = plt.subplot(2, 4, 6)
    ax6.plot(history["epoch"], history["ips"], marker='o', label="IPS")
    ax6.plot(history["epoch"], history["wis"], marker='s', label="WIS")
    ax6.axhline(y=logging_ctr, color='r', linestyle='--', label=f"Logging={logging_ctr:.4f}")
    ax6.set_title("IPS / WIS / Logging")
    ax6.legend()

    # ESS
    ax7 = plt.subplot(2, 4, 7)
    ax7.plot(history["epoch"], history["ess"], marker='o', color='purple')
    ax7.set_title("Effective Sample Size")
    ax7.set_xlabel("Epoch")

    # Final comparison
    ax8 = plt.subplot(2, 4, 8)
    final_vals = [logging_ctr, history["ips"][-1], history["wis"][-1]]
    labels = ["Logging", "IPS", "WIS"]
    bars = ax8.bar(labels, final_vals, color=['grey', 'orange', 'green'], edgecolor='black')
    ax8.set_title("Final CTR Estimates")
    for b, v in zip(bars, final_vals):
        ax8.text(b.get_x() + b.get_width()/2, v, f"{v:.4f}", ha="center", va="bottom")

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, f"ppo_offpolicy_{TIMESTAMP}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure saved: {fig_path}")
    plt.show()

    # ============================================================
    # RAPPORT FINAL
    # ============================================================

    print("\n" + "="*70)
    print("FINAL REPORT - PPO OFF-POLICY")
    print("="*70 + "\n")

    final_ips = history["ips"][-1]
    final_wis = history["wis"][-1]
    final_ess = history["ess"][-1]
    final_impr = history["wis_improvement"][-1]
    final_ess_ratio = final_ess / len(df_val) * 100

    print(f"Baseline (Logging) CTR : {logging_ctr:.6f}")
    print(f"PPO IPS estimate       : {final_ips:.6f}")
    print(f"PPO WIS estimate       : {final_wis:.6f}")
    print(f"PPO ESS                : {final_ess:.1f} ({final_ess_ratio:.1f}% of N)")
    print(f"WIS improvement        : {final_impr:+.2f}% vs logging\n")

    # Sauvegarde historique
    hist_path = os.path.join(RESULTS_DIR, f"ppo_offpolicy_history_{TIMESTAMP}.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"✅ History saved: {hist_path}")


if __name__ == "__main__":
    main()
