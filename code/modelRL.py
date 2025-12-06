"""
================================================================
OFFLINE REINFORCEMENT LEARNING - TRAINING COMPLET
================================================================

Objective: Apprendre une meilleure politique pour les banners
à partir des données historiques avec propensities.

Algorithm: REINFORCE Off-Policy avec:
- Importance Weights (IPS/WIS)
- KL Divergence Constraint
- Entropy Regularization
- Value Function Baseline
================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ================================================================
# 1. CONFIGURATION
# ================================================================

# Paths
DATA_PATH = r"data\processed\propensity.csv"
RESULTS_DIR = r"results/rs_model"
os.makedirs(RESULTS_DIR, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Data config
MAX_SAMPLES = 200_000          # Sous-échantillonnage pour vitesse
TEST_SIZE = 0.2
RANDOM_SEED = 42

# RL Config
BATCH_SIZE = 2048
EPOCHS = 15
LR = 5e-5
MAX_IMPORTANCE_WEIGHT = 50.0

# Regularization
ENT_COEF = 0.1                 # Entropy coefficient (exploration)
KL_COEF = 0.01                 # KL constraint coefficient (stay close to logging)
GRAD_CLIP = 1.0

# Data config
ACTION_COL = "banner_pos"
REWARD_COL = "click"
PROP_COL = "propensity"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🖥️  Device: {DEVICE}")


# ================================================================
# 2. DATASET CLASS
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
# 3. POLICY NETWORK
# ================================================================

class PolicyNet(nn.Module):
    """Policy + Value Network"""
    def __init__(self, in_dim, n_actions, hidden_dim=256):
        super().__init__()
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # Policy head (logits)
        self.logits_head = nn.Linear(128, n_actions)
        
        # Value head (baseline)
        self.value_head = nn.Linear(128, 1)
    
    def forward(self, x):
        z = self.backbone(x)
        logits = self.logits_head(z)
        value = self.value_head(z).squeeze(-1)
        return logits, value


# ================================================================
# 4. TRAINING STEP
# ================================================================

def reinforce_step_offline(model, opt, X, a_log, r, p_log,
                           ent_coef=ENT_COEF,
                           kl_coef=KL_COEF,
                           max_iw=MAX_IMPORTANCE_WEIGHT,
                           grad_clip=GRAD_CLIP):
    """One training step of offline REINFORCE"""
    
    X = X.to(DEVICE)
    a_log = a_log.to(DEVICE)
    r = r.to(DEVICE)
    p_log = p_log.to(DEVICE)
    
    # Forward pass
    logits, values = model(X)
    dist = Categorical(logits=logits)
    
    # Log probabilities
    logp = dist.log_prob(a_log)              # [B]
    ent = dist.entropy().mean()              # scalar
    
    # Probabilities of logged actions
    pi_a = dist.probs.gather(1, a_log.view(-1, 1)).squeeze(1)  # [B]
    
    # Importance weights w = π / μ (clipped)
    w = (pi_a / p_log.clamp(min=1e-6)).clamp(max=max_iw)
    
    # Return = reward (1-step bandit)
    ret = r
    
    # ===== ADVANTAGE =====
    with torch.no_grad():
        adv = ret - values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # Normalize
    
    # ===== LOSSES =====
    # Policy gradient loss
    pg_loss = -(w * logp * adv).mean()
    
    # Value loss
    v_loss = 0.5 * (values - ret).pow(2).mean()
    
    # KL divergence constraint
    log_kl = -logp + torch.log(p_log.clamp(min=1e-6))
    kl_penalty = log_kl.mean()
    
    # Total loss
    loss = pg_loss + v_loss - ent_coef * ent + kl_coef * kl_penalty
    
    # Backward
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    
    return {
        "loss": float(loss.item()),
        "pg_loss": float(pg_loss.item()),
        "v_loss": float(v_loss.item()),
        "entropy": float(ent.item()),
        "kl_div": float(kl_penalty.item()),
        "mean_w": float(w.mean().item()),
        "max_w": float(w.max().item()),
        "min_w": float(w.min().item()),
    }


# ================================================================
# 5. EVALUATION
# ================================================================

@torch.no_grad()
def evaluate_ips_wis(model, loader, max_iw=MAX_IMPORTANCE_WEIGHT):
    """Evaluate model using IPS and WIS estimators"""
    model.eval()
    all_rewards = []
    all_weights = []
    
    for X, a_log, r, p_log in loader:
        X = X.to(DEVICE)
        a_log = a_log.to(DEVICE)
        r = r.to(DEVICE)
        p_log = p_log.to(DEVICE)
        
        logits, _ = model(X)
        dist = Categorical(logits=logits)
        
        pi_a = dist.probs.gather(1, a_log.view(-1, 1)).squeeze(1)
        w = (pi_a / p_log.clamp(min=1e-6)).clamp(max=max_iw)
        
        all_rewards.append(r.cpu())
        all_weights.append(w.cpu())
    
    rewards = torch.cat(all_rewards)
    weights = torch.cat(all_weights)
    
    # IPS estimator
    ips = torch.mean(weights * rewards)
    
    # WIS estimator (normalized)
    sum_w = torch.sum(weights)
    if sum_w.item() > 0:
        wis = torch.sum(weights * rewards) / sum_w
    else:
        wis = torch.tensor(0.0)
    
    # ESS (Effective Sample Size)
    ess = (sum_w**2) / torch.sum(weights**2)
    
    return {
        "ips": float(ips.item()),
        "wis": float(wis.item()),
        "ess": float(ess.item()),
        "mean_w": float(weights.mean().item()),
        "max_w": float(weights.max().item()),
        "std_w": float(weights.std().item()),
    }


# ================================================================
# 6. MAIN TRAINING
# ================================================================

def main():
    print("\n" + "="*70)
    print("OFFLINE REINFORCEMENT LEARNING - AVAZU BANNER PLACEMENT")
    print("="*70)
    
    # ===== LOAD DATA =====
    print(f"\nLoading data from: {DATA_PATH}")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    print(f"   Shape: {df.shape}")
    
    # Subsample if needed
    if len(df) > MAX_SAMPLES:
        df = df.sample(n=MAX_SAMPLES, random_state=RANDOM_SEED)
        print(f"    Subsampled to {MAX_SAMPLES} for faster training")
    
    # ===== DATA PREPARATION =====
    print(f"\nData preparation:")
    
    # Clip propensities
    df[PROP_COL] = df[PROP_COL].clip(lower=0.01, upper=1.0)
    
    # State columns = all except action, reward, propensity
    state_cols = [c for c in df.columns 
                  if c not in [ACTION_COL, REWARD_COL, PROP_COL]]
    print(f"   State columns: {len(state_cols)}")
    print(f"   Features: {state_cols}")
    
    # Handle categorical columns
    cat_cols = [c for c in state_cols if df[c].dtype == "object"]
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes
    
    # Train/Val split
    df_train, df_val = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, 
        stratify=df[ACTION_COL]
    )
    
    # Normalize numeric columns
    num_cols = [c for c in state_cols if c not in cat_cols]
    scaler = StandardScaler()
    df_train[num_cols] = scaler.fit_transform(df_train[num_cols])
    df_val[num_cols] = scaler.transform(df_val[num_cols])
    
    # Remap actions to 0..K-1
    unique_actions = sorted(df[ACTION_COL].unique())
    action_to_idx = {a: i for i, a in enumerate(unique_actions)}
    df_train[ACTION_COL] = df_train[ACTION_COL].map(action_to_idx)
    df_val[ACTION_COL] = df_val[ACTION_COL].map(action_to_idx)
    
    n_actions = len(unique_actions)
    in_dim = len(state_cols)
    
    print(f"\n Data Info:")
    print(f"   Train size: {len(df_train):,}")
    print(f"   Val size: {len(df_val):,}")
    print(f"   State dim: {in_dim}")
    print(f"   Actions: {unique_actions} → 0..{n_actions-1}")
    
    logging_ctr = df_val[REWARD_COL].mean()
    print(f"   Logging CTR (val): {logging_ctr:.6f}")
    
    # ===== CREATE DATASETS & LOADERS =====
    train_ds = BanditDataset(df_train, state_cols, ACTION_COL, REWARD_COL, PROP_COL)
    val_ds = BanditDataset(df_val, state_cols, ACTION_COL, REWARD_COL, PROP_COL)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # ===== MODEL & OPTIMIZER =====
    model = PolicyNet(in_dim, n_actions).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    
    print(f"\n Model Config:")
    print(f"   Device: {DEVICE}")
    print(f"   Input: {in_dim} features")
    print(f"   Output: {n_actions} actions")
    print(f"   Learning rate: {LR}")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Epochs: {EPOCHS}")
    
    print(f"\n Regularization:")
    print(f"   ENT_COEF: {ENT_COEF} (exploration)")
    print(f"   KL_COEF: {KL_COEF} (constraint)")
    print(f"   MAX_IW: {MAX_IMPORTANCE_WEIGHT}")
    
    # ===== TRAINING HISTORY =====
    history = {
        "epoch": [],
        "loss": [],
        "pg_loss": [],
        "v_loss": [],
        "entropy": [],
        "kl_div": [],
        "mean_w": [],
        "max_w": [],
        "ips": [],
        "wis": [],
        "ess": [],
        "wis_improvement": [],
    }
    
    # ===== TRAINING LOOP =====
    print("\n" + "="*70)
    print("TRAINING")
    print("="*70 + "\n")
    
    best_wis = -np.inf
    patience = 5
    patience_counter = 0
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_pg_loss = 0.0
        total_v_loss = 0.0
        total_ent = 0.0
        total_kl = 0.0
        total_mean_w = 0.0
        total_max_w = 0.0
        n_batches = 0
        
        for X, a_log, r, p_log in train_loader:
            stats = reinforce_step_offline(model, opt, X, a_log, r, p_log)
            total_loss += stats["loss"]
            total_pg_loss += stats["pg_loss"]
            total_v_loss += stats["v_loss"]
            total_ent += stats["entropy"]
            total_kl += stats["kl_div"]
            total_mean_w += stats["mean_w"]
            total_max_w += stats["max_w"]
            n_batches += 1
        
        # Averages
        avg_loss = total_loss / n_batches
        avg_pg_loss = total_pg_loss / n_batches
        avg_v_loss = total_v_loss / n_batches
        avg_ent = total_ent / n_batches
        avg_kl = total_kl / n_batches
        avg_mean_w = total_mean_w / n_batches
        avg_max_w = total_max_w / n_batches
        
        # Evaluation
        eval_metrics = evaluate_ips_wis(model, val_loader)
        ips_val = eval_metrics["ips"]
        wis_val = eval_metrics["wis"]
        ess_val = eval_metrics["ess"]
        wis_improvement = ((wis_val - logging_ctr) / logging_ctr) * 100
        
        # Store history
        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)
        history["pg_loss"].append(avg_pg_loss)
        history["v_loss"].append(avg_v_loss)
        history["entropy"].append(avg_ent)
        history["kl_div"].append(avg_kl)
        history["mean_w"].append(avg_mean_w)
        history["max_w"].append(avg_max_w)
        history["ips"].append(ips_val)
        history["wis"].append(wis_val)
        history["ess"].append(ess_val)
        history["wis_improvement"].append(wis_improvement)
        
        # Early stopping
        if wis_val > best_wis:
            best_wis = wis_val
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"best_model_{TIMESTAMP}.pt"))
        else:
            patience_counter += 1
        
        # Print progress
        verdict = "✅" if wis_val > logging_ctr else "❌"
        print(f"[Epoch {epoch:2d}/{EPOCHS}] {verdict}")
        print(f"  Loss: {avg_loss:.4f} (pg={avg_pg_loss:.4f}, v={avg_v_loss:.4f})")
        print(f"  Entropy: {avg_ent:.4f} | KL: {avg_kl:.4f}")
        print(f"  Weights: mean={avg_mean_w:.4f}, max={avg_max_w:.2f}")
        print(f"  IPS: {ips_val:.6f} | WIS: {wis_val:.6f} | ESS: {ess_val:.1f}")
        print(f"  WIS improvement: {wis_improvement:+.2f}% vs logging policy")
        print()
        
        if patience_counter >= patience:
            print(f"⏹️  Early stopping at epoch {epoch}")
            break
    
    # ===== VISUALIZATION =====
    print("="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70 + "\n")
    
    sns.set_style("darkgrid")
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Loss
    ax1 = plt.subplot(3, 4, 1)
    ax1.plot(history["epoch"], history["loss"], marker='o', linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Total Loss")
    ax1.grid(True, alpha=0.3)
    
    # 2. Policy vs Value Loss
    ax2 = plt.subplot(3, 4, 2)
    ax2.plot(history["epoch"], history["pg_loss"], marker='o', label='Policy', linewidth=2)
    ax2.plot(history["epoch"], history["v_loss"], marker='s', label='Value', linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Policy vs Value Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Entropy
    ax3 = plt.subplot(3, 4, 3)
    ax3.plot(history["epoch"], history["entropy"], marker='o', color='green', linewidth=2)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Entropy")
    ax3.set_title("Entropy (Exploration)")
    ax3.grid(True, alpha=0.3)
    
    # 4. KL Divergence
    ax4 = plt.subplot(3, 4, 4)
    ax4.plot(history["epoch"], history["kl_div"], marker='o', color='orange', linewidth=2)
    ax4.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("KL Divergence")
    ax4.set_title("KL Divergence")
    ax4.grid(True, alpha=0.3)
    
    # 5. Importance Weights
    ax5 = plt.subplot(3, 4, 5)
    ax5.plot(history["epoch"], history["mean_w"], marker='o', label='Mean', linewidth=2)
    ax5.plot(history["epoch"], history["max_w"], marker='s', label='Max', linewidth=2)
    ax5.axhline(y=MAX_IMPORTANCE_WEIGHT, color='r', linestyle='--', label=f'Clip={MAX_IMPORTANCE_WEIGHT}')
    ax5.set_xlabel("Epoch")
    ax5.set_ylabel("Weight")
    ax5.set_title("Importance Weights")
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. IPS vs WIS
    ax6 = plt.subplot(3, 4, 6)
    ax6.plot(history["epoch"], history["ips"], marker='o', label='IPS', linewidth=2)
    ax6.plot(history["epoch"], history["wis"], marker='s', label='WIS', linewidth=2)
    ax6.axhline(y=logging_ctr, color='r', linestyle='--', label=f'Logging={logging_ctr:.4f}')
    ax6.set_xlabel("Epoch")
    ax6.set_ylabel("CTR Estimate")
    ax6.set_title("IPS vs WIS")
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. WIS Improvement
    ax7 = plt.subplot(3, 4, 7)
    colors = ['green' if x > 0 else 'red' for x in history["wis_improvement"]]
    ax7.bar(history["epoch"], history["wis_improvement"], color=colors, alpha=0.7)
    ax7.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax7.set_xlabel("Epoch")
    ax7.set_ylabel("Improvement (%)")
    ax7.set_title("WIS Improvement vs Logging")
    ax7.grid(True, alpha=0.3, axis='y')
    
    # 8. ESS
    ax8 = plt.subplot(3, 4, 8)
    ax8.plot(history["epoch"], history["ess"], marker='o', color='purple', linewidth=2)
    ax8.axhline(y=len(df_val) * 0.1, color='r', linestyle='--', alpha=0.5, label='10% of N')
    ax8.set_xlabel("Epoch")
    ax8.set_ylabel("ESS")
    ax8.set_title("Effective Sample Size")
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. ESS Ratio
    ax9 = plt.subplot(3, 4, 9)
    ess_ratio = [e / len(df_val) * 100 for e in history["ess"]]
    ax9.plot(history["epoch"], ess_ratio, marker='o', color='darkblue', linewidth=2)
    ax9.axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='Target: 10%')
    ax9.set_xlabel("Epoch")
    ax9.set_ylabel("ESS / N (%)")
    ax9.set_title("ESS Ratio")
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # 10. Comparison
    ax10 = plt.subplot(3, 4, 10)
    final_metrics = ['Logging', 'IPS', 'WIS']
    final_values = [logging_ctr, history["ips"][-1], history["wis"][-1]]
    colors_bar = ['gray', 'orange', 'green']
    bars = ax10.bar(final_metrics, final_values, color=colors_bar, alpha=0.7, edgecolor='black')
    ax10.set_ylabel("CTR")
    ax10.set_title("Final Comparison")
    ax10.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, final_values):
        height = bar.get_height()
        ax10.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 11. Summary
    ax11 = plt.subplot(3, 4, 11)
    ax11.axis('off')
    summary_text = f"""
FINAL RESULTS

Logging CTR: {logging_ctr:.6f}
Final IPS: {history['ips'][-1]:.6f}
Final WIS: {history['wis'][-1]:.6f}

WIS Improvement: {history['wis_improvement'][-1]:+.2f}%
Final ESS: {history['ess'][-1]:.1f}
ESS Ratio: {ess_ratio[-1]:.1f}%

Entropy: {history['entropy'][-1]:.4f}
KL div: {history['kl_div'][-1]:.4f}

Verdict: {'BETTER' if history['wis'][-1] > logging_ctr else 'WORSE'}
    """
    ax11.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 12. Config
    ax12 = plt.subplot(3, 4, 12)
    ax12.axis('off')
    config_text = f"""
CONFIG

ENT_COEF: {ENT_COEF}
KL_COEF: {KL_COEF}
LR: {LR}
BATCH_SIZE: {BATCH_SIZE}
EPOCHS: {EPOCHS}

Propensity clip: [0.01, 1.0]
Max IW: {MAX_IMPORTANCE_WEIGHT}
Grad clip: {GRAD_CLIP}
    """
    ax12.text(0.1, 0.5, config_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"results_{TIMESTAMP}.png"), dpi=300, bbox_inches='tight')
    print(f"✅ Figure saved: {os.path.join(RESULTS_DIR, f'results_{TIMESTAMP}.png')}\n")
    plt.show()
    
    # ===== FINAL REPORT =====
    print("="*70)
    print("FINAL REPORT")
    print("="*70 + "\n")
    
    print(f"Baseline (Logging Policy):")
    print(f"  CTR: {logging_ctr:.6f}\n")
    
    print(f"Final Model:")
    print(f"  IPS: {history['ips'][-1]:.6f}")
    print(f"  WIS: {history['wis'][-1]:.6f}")
    print(f"  ESS: {history['ess'][-1]:.1f} ({ess_ratio[-1]:.1f}% of N)\n")
    
    improvement = history['wis_improvement'][-1]
    print(f"Improvement:")
    print(f"  WIS vs Logging: {improvement:+.2f}%")
    
    if improvement > 0:
        print(f"  Result: BETTER POLICY ✅")
        print(f"  → Continue with current approach")
    else:
        print(f"  Result: WORSE POLICY ❌")
        print(f"  → Try Option B (filter rare actions)")
    
    print(f"\nExploration & Regularization:")
    print(f"  Final Entropy: {history['entropy'][-1]:.4f}")
    if history['entropy'][-1] > 0.5:
        print(f"    → Good exploration ✅")
    elif history['entropy'][-1] > 0.1:
        print(f"    → Moderate exploration")
    else:
        print(f"    → Low exploration ⚠️")
    
    print(f"  Final KL divergence: {history['kl_div'][-1]:.4f}")
    print(f"  Max Importance Weight: {max(history['max_w']):.2f}/{MAX_IMPORTANCE_WEIGHT}")
    
    # Save results to CSV
    results_df = pd.DataFrame(history)
    results_df.to_csv(os.path.join(RESULTS_DIR, f"history_{TIMESTAMP}.csv"), index=False)
    print(f"\n✅ Results saved to: {os.path.join(RESULTS_DIR, f'history_{TIMESTAMP}.csv')}")


if __name__ == "__main__":
    main()