"""
================================================================
CALCUL CORRECT DES PROPENSITY SCORES - AVAZU DATASET
================================================================

Propensity = P(action a was taken | context s)

Approche : Stratification par contexte (device_type, hour_of_day)
- Capture les variations contextuelles
- Pas de biais de modèle
================================================================
"""

import os
import numpy as np
import pandas as pd

# ================================================================
# 1. CONFIGURATION
# ================================================================

DATA_PATH = r"data\processed\train_cleaned.csv"
OUTPUT_PATH = r"data\processed\propensity.csv"

ACTION_COL = "banner_pos"   # action prise
REWARD_COL = "click"        # reward binaire

# Colonnes pour la stratification contextuelle
# (ces colonnes capturent les variations principales)
CONTEXT_COLS = ["device_type", "hour_of_day", "device_conn_type"]


# ================================================================
# 2. CHARGEMENT DES DONNÉES
# ================================================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("="*70)
print("CHARGEMENT DATASET")
print("="*70)
print(f"Shape: {df.shape}")
print(f"\nColonnes disponibles:")
for i, col in enumerate(df.columns):
    print(f"  {i+1}. {col}")

# Vérifications
for col in [ACTION_COL, REWARD_COL] + CONTEXT_COLS:
    if col not in df.columns:
        raise ValueError(f"Colonne manquante: {col}")

print(f"\n✅ Toutes les colonnes requises trouvées")


# ================================================================
# 3. NETTOYAGE BASIQUE
# ================================================================

print("\n" + "="*70)
print("NETTOYAGE DES DONNÉES")
print("="*70)

print(f"\nValeurs manquantes avant nettoyage:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("  Aucune valeur manquante")

# Supprimer les NaN si présents
df = df.dropna(subset=[ACTION_COL, REWARD_COL] + CONTEXT_COLS)
print(f"\nAprès suppression NaN: {len(df)} lignes")


# ================================================================
# 4. DIAGNOSTIC PRE-CALCUL
# ================================================================

print("\n" + "="*70)
print("DIAGNOSTIC PRE-CALCUL")
print("="*70)

print(f"\nAction (banner_pos):")
print(f"  - Valeurs uniques: {df[ACTION_COL].nunique()}")
print(f"  - Type: {df[ACTION_COL].dtype}")
print(f"  - Distribution:")
action_dist = df[ACTION_COL].value_counts().sort_index()
for action, count in action_dist.items():
    pct = (count / len(df)) * 100
    print(f"      Action {action}: {count:6d} ({pct:5.2f}%)")

print(f"\nReward (click):")
print(f"  - CTR global: {df[REWARD_COL].mean():.4f}")
print(f"  - Clicks: {df[REWARD_COL].sum()} / {len(df)}")

print(f"\nContexte:")
for col in CONTEXT_COLS:
    print(f"  - {col}:")
    print(f"      Valeurs uniques: {df[col].nunique()}")
    print(f"      Type: {df[col].dtype}")


# ================================================================
# 5. MÉTHODE 1 : FRÉQUENCE EMPIRIQUE SIMPLE
# ================================================================

print("\n" + "="*70)
print("MÉTHODE 1 : FRÉQUENCE EMPIRIQUE SIMPLE")
print("="*70)

# Propensity = P(action a) globalement
action_counts = df[ACTION_COL].value_counts()
total_samples = len(df)
action_probs_simple = action_counts / total_samples

print("\nP(action a) - Fréquence simple:")
for action in sorted(df[ACTION_COL].unique()):
    prob = action_probs_simple.get(action, 0)
    print(f"  Action {action}: {prob:.6f}")

propensity_simple = df[ACTION_COL].map(action_probs_simple)

print(f"\nPropensity (simple):")
print(f"  - Mean: {propensity_simple.mean():.6f}")
print(f"  - Min:  {propensity_simple.min():.6f}")
print(f"  - Max:  {propensity_simple.max():.6f}")
print(f"  - Std:  {propensity_simple.std():.6f}")


# ================================================================
# 6. MÉTHODE 2 : FRÉQUENCE STRATIFIÉE PAR CONTEXTE (MEILLEUR)
# ================================================================

print("\n" + "="*70)
print("MÉTHODE 2 : FRÉQUENCE STRATIFIÉE PAR CONTEXTE")
print("="*70)

print(f"\nStratification par: {CONTEXT_COLS}")

# Grouper par contexte et calculer la propensity locale
propensity_stratified = df.groupby(CONTEXT_COLS)[ACTION_COL].transform(
    lambda x: x.map(x.value_counts(normalize=True))
)

print(f"\nPropensity (stratifiée):")
print(f"  - Mean: {propensity_stratified.mean():.6f}")
print(f"  - Min:  {propensity_stratified.min():.6f}")
print(f"  - Max:  {propensity_stratified.max():.6f}")
print(f"  - Std:  {propensity_stratified.std():.6f}")

# Nombre de groupes de contexte
n_context_groups = df.groupby(CONTEXT_COLS).size().shape[0]
print(f"\nNombre de groupes de contexte: {n_context_groups}")


# ================================================================
# 7. COMPARAISON DES DEUX MÉTHODES
# ================================================================

print("\n" + "="*70)
print("COMPARAISON SIMPLE VS STRATIFIÉE")
print("="*70)

diff = (propensity_simple - propensity_stratified).abs()
print(f"\nDifférences entre simple et stratifiée:")
print(f"  - Mean diff: {diff.mean():.6f}")
print(f"  - Max diff:  {diff.max():.6f}")
print(f"  - Correlation: {propensity_simple.corr(propensity_stratified):.4f}")

# Exemples
print(f"\nExemples de propensities:")
sample_df = df[[ACTION_COL, REWARD_COL] + CONTEXT_COLS].head(10).copy()
sample_df['propensity_simple'] = propensity_simple.head(10).values
sample_df['propensity_stratified'] = propensity_stratified.head(10).values
print(sample_df.to_string(index=False))


# ================================================================
# 8. SÉLECTION : STRATIFIÉE (MEILLEURE)
# ================================================================

print("\n" + "="*70)
print("SÉLECTION DE LA MÉTHODE")
print("="*70)

df['propensity'] = propensity_stratified

print("\n✅ Propensity stratifiée sélectionnée")
print("\nRaison:")
print("  ✓ Capture les variations selon device_type, hour_of_day, device_conn_type")
print("  ✓ Plus représentative de la vraie logging policy")
print("  ✓ Meilleur pour offline RL")


# ================================================================
# 9. CLIPPING DES PROPENSITIES (IMPORTANT!)
# ================================================================

print("\n" + "="*70)
print("CLIPPING DES PROPENSITIES")
print("="*70)

print(f"\nAvant clipping:")
print(f"  - Min: {df['propensity'].min():.8f}")
print(f"  - Max: {df['propensity'].max():.6f}")

# Clipping pour éviter des valeurs extrêmes
# Garde les propensities dans [0.01, 1.0]
PROP_MIN = 0.01
PROP_MAX = 1.0
n_clipped_low = (df['propensity'] < PROP_MIN).sum()
n_clipped_high = (df['propensity'] > PROP_MAX).sum()

df['propensity'] = df['propensity'].clip(lower=PROP_MIN, upper=PROP_MAX)

print(f"\nAprès clipping [{PROP_MIN}, {PROP_MAX}]:")
print(f"  - Min: {df['propensity'].min():.8f}")
print(f"  - Max: {df['propensity'].max():.6f}")
print(f"  - Lignes clippées (min): {n_clipped_low}")
print(f"  - Lignes clippées (max): {n_clipped_high}")


# ================================================================
# 10. VALIDATION ET DIAGNOSTIC FINAL
# ================================================================

print("\n" + "="*70)
print("VALIDATION FINALE")
print("="*70)

# 1. Distribution des propensities
print("\nDistribution des propensities:")
print(df['propensity'].describe())

# 2. Propensity par action
print("\nPropensity par action:")
prop_by_action = df.groupby(ACTION_COL)['propensity'].agg(
    ['count', 'mean', 'min', 'max', 'std']
)
print(prop_by_action)

# 3. Propensity par contexte clé
print("\nPropensity par device_type:")
prop_by_device = df.groupby('device_type')['propensity'].agg(
    ['count', 'mean', 'min', 'max']
)
print(prop_by_device)

print("\nPropensity par hour_of_day:")
prop_by_hour = df.groupby('hour_of_day')['propensity'].agg(
    ['count', 'mean', 'min', 'max']
)
print(prop_by_hour.head(10))

# 4. Vérification théorique
n_actions = df[ACTION_COL].nunique()
expected_mean = 1.0 / n_actions
actual_mean = df['propensity'].mean()

print(f"\nVérification théorique:")
print(f"  - Nombre d'actions: {n_actions}")
print(f"  - Expected mean (1/K): {expected_mean:.6f}")
print(f"  - Actual mean: {actual_mean:.6f}")
print(f"  - Ratio: {actual_mean / expected_mean:.2f}x")

# 5. Red flags
print("\nValidation:")
flags = False

if df['propensity'].min() < 0.001:
    print(f"  ⚠️  Propensities très faibles (min={df['propensity'].min():.8f})")
    print(f"      → Variance très élevée dans IPS/WIS")
    flags = True

if df['propensity'].isna().sum() > 0:
    print(f"  ⚠️  {df['propensity'].isna().sum()} valeurs NaN")
    flags = True

if df['propensity'].std() > df['propensity'].mean() * 3:
    print(f"  ⚠️  Propensities très variables (std/mean={df['propensity'].std() / df['propensity'].mean():.2f})")
    print(f"      → Variance élevée dans importance weights")
    flags = True

if not flags:
    print(f"  ✅ Validations réussies!")


# ================================================================
# 11. SAUVEGARDE
# ================================================================

print("\n" + "="*70)
print("SAUVEGARDE")
print("="*70)

df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Dataset avec propensities sauvegardé!")
print(f"   Chemin: {OUTPUT_PATH}")
print(f"   Shape: {df.shape}")
print(f"\nColonnes finales ({len(df.columns)}):")
for col in df.columns:
    print(f"   - {col}")

# Aperçu final
print("\nAperçu final (10 premières lignes):")
display_cols = [ACTION_COL, REWARD_COL] + CONTEXT_COLS + ['propensity']
print(df[display_cols].head(10).to_string(index=False))


# ================================================================
# 12. SUMMARY POUR OFFLINE RL
# ================================================================

print("\n" + "="*70)
print("RÉSUMÉ POUR OFFLINE RL")
print("="*70)

n_features = len([c for c in df.columns if c not in [ACTION_COL, REWARD_COL, 'propensity']])

