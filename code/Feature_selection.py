# ================================================================
#   FEATURE SELECTION POUR AVAZU CTR (APRÈS FEATURE ENGINEERING)
#   - Calcul de la cardinalité, CTR Range, Mutual Information
#   - Sélection automatique des champs à garder / supprimer
#   - Sortie : train_cleaned.parquet / train_cleaned.csv
# ================================================================

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings("ignore")

# ================================================================
# 1. CONFIGURATION GÉNÉRALE
# ================================================================

# Dataset après feature engineering
DATA_PATH = "data/processed/working_sample_fe.parquet"

# Paramètres
TARGET_COL = "click"
MIN_SAMPLES_PER_VALUE = 100       # seuil pour filtrer les valeurs rares dans CTR
MAX_CARDINALITY_AUTO_DROP = 1e6   # si une colonne a > 1M valeurs uniques → drop auto

OUTPUT_DIR = "results/feature_selection"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FEATURE_SCORES = os.path.join(OUTPUT_DIR, "feature_scores_parquet.csv")

OUTPUT_CLEAN_PARQUET = "data/processed/train_cleaned.parquet"
OUTPUT_CLEAN_CSV = "data/processed/train_cleaned.csv"
os.makedirs(os.path.dirname(OUTPUT_CLEAN_PARQUET), exist_ok=True)


# ================================================================
# 2. CHARGEMENT DU DATASET
# ================================================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Fichier introuvable : {DATA_PATH}")

print(f"\n📂 Chargement du fichier Parquet (après Feature Engineering) : {DATA_PATH}\n")
df = pd.read_parquet(DATA_PATH)

if TARGET_COL not in df.columns:
    raise KeyError(f"❌ La colonne cible '{TARGET_COL}' n'existe pas dans le dataset !")

print(f"✔ Données chargées : {df.shape[0]:,} lignes × {df.shape[1]} colonnes\n")


# ================================================================
# 3. LISTES DE COLONNES PAR GROUPE (INFO LOG UNIQUEMENT)
# ================================================================

site_cols = ["site_id", "site_domain", "site_category"]
app_cols = ["app_id", "app_domain", "app_category"]
device_cols = ["device_id", "device_ip", "device_model", "device_type", "device_conn_type"]
ad_cols = ["C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21"]
time_cols = ["hour_of_day", "day", "month", "year", "weekday"]

site_cols = [c for c in site_cols if c in df.columns]
app_cols = [c for c in app_cols if c in df.columns]
device_cols = [c for c in device_cols if c in df.columns]
ad_cols = [c for c in ad_cols if c in df.columns]
time_cols = [c for c in time_cols if c in df.columns]

print("🌐 Colonnes site   :", site_cols)
print("📱 Colonnes app    :", app_cols)
print("📟 Colonnes device :", device_cols)
print("📢 Colonnes ads    :", ad_cols)
print("⏱ Colonnes temps  :", time_cols, "\n")


# ================================================================
# 4. FONCTIONS : CARDINALITÉ, CTR RANGE, MUTUAL INFO
# ================================================================

def compute_cardinality_and_ctr(full_df: pd.DataFrame, col: str, target: str) -> tuple:
    """Retourne (cardinalité, CTR_range, CTR_std) pour une colonne."""
    cardinality = full_df[col].nunique()

    grp = full_df.groupby(col)[target].agg(["mean", "size"])
    grp_filtered = grp[grp["size"] >= MIN_SAMPLES_PER_VALUE]

    if len(grp_filtered) < 2:
        return cardinality, 0.0, 0.0
    else:
        ctr_range = float(grp_filtered["mean"].max() - grp_filtered["mean"].min())
        ctr_std = float(grp_filtered["mean"].std())
        return cardinality, ctr_range, ctr_std


def compute_mutual_info(full_df: pd.DataFrame, col: str, target: str) -> float:
    """Calcule la Mutual Information entre une colonne et la cible binaire."""
    x = full_df[col]
    y = full_df[target].values

    # Encodage simple en entiers pour MI
    if pd.api.types.is_categorical_dtype(x):
        x_enc = x.cat.codes.values.reshape(-1, 1)
    else:
        if x.dtype == "object":
            x = x.astype("category")
            x_enc = x.cat.codes.values.reshape(-1, 1)
        else:
            x_enc = x.values.reshape(-1, 1)

    return float(mutual_info_classif(x_enc, y, discrete_features=True)[0])


# ================================================================
# 5. CALCUL DES SCORES (CTR Range, MI, Cardinalité)
# ================================================================

feature_results = []
print("📊 Calcul des métriques (cardinalité, CTR_range, CTR_std, MI)...\n")

for col in df.columns:
    if col == TARGET_COL:
        continue

    print(f"➡ {col} ...", end=" ", flush=True)

    cardinality, ctr_range, ctr_std = compute_cardinality_and_ctr(df, col, TARGET_COL)

    try:
        mi = compute_mutual_info(df, col, TARGET_COL)
    except Exception:
        mi = 0.0

    # Score combiné : plus il est grand, plus la feature est considérée importante
    combined_score = mi * ctr_range * np.log1p(cardinality)

    feature_results.append({
        "Column": col,
        "Cardinality": int(cardinality),
        "CTR_Range": round(ctr_range, 6),
        "CTR_Std": round(ctr_std, 6),
        "Mutual_Info": round(mi, 6),
        "Combined_Score": round(combined_score, 6),
    })

    print(f"card={cardinality:,} | MI={mi:.5f} | CTR_range={ctr_range:.5f} | Score={combined_score:.3f}")

feature_scores = (
    pd.DataFrame(feature_results)
    .sort_values("Combined_Score", ascending=False)
    .reset_index(drop=True)
)

print("\n✅ Calcul des scores terminé.\n")
feature_scores.to_csv(OUTPUT_FEATURE_SCORES, index=False)
print(f"💾 Scores sauvegardés dans : {OUTPUT_FEATURE_SCORES}\n")


# ================================================================
# 6. LOGIQUE DE SUPPRESSION AUTOMATIQUE DES FEATURES
# ================================================================

# Colonnes à supprimer manuellement (identifiants / ultra spécifiques)
manual_drop_cols = ["id", "device_id", "device_ip", "site_id", "app_id"]
manual_drop_cols = [c for c in manual_drop_cols if c in df.columns]

# Colonnes à très forte cardinalité (si tu veux une règle auto en plus)
auto_high_card_drop = feature_scores[
    feature_scores["Cardinality"] > MAX_CARDINALITY_AUTO_DROP
]["Column"].tolist()

columns_to_drop = sorted(set(manual_drop_cols + auto_high_card_drop))

print("🗑 Colonnes supprimées automatiquement :", columns_to_drop, "\n")

df_clean = df.drop(columns=columns_to_drop, errors="ignore")

# Sauvegarde dataset nettoyé
df_clean.to_parquet(OUTPUT_CLEAN_PARQUET, index=False)
df_clean.to_csv(OUTPUT_CLEAN_CSV, index=False)

print(f"💾 Dataset nettoyé sauvegardé → {OUTPUT_CLEAN_PARQUET}")
print(f"💾 Dataset nettoyé sauvegardé → {OUTPUT_CLEAN_CSV}\n")


# ================================================================
# 7. RÉSUMÉ FINAL
# ================================================================

print("=" * 80)
print("RÉSUMÉ FINAL : FEATURE SELECTION APRÈS FEATURE ENGINEERING")
print("=" * 80)
print("Colonnes supprimées :", columns_to_drop, "\n")
print("Top 10 colonnes les plus importantes (Combined_Score) :")
print(feature_scores.head(10).to_string(index=False))
print("=" * 80)
