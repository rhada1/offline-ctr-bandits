# ================================================================
#   FEATURE ENGINEERING POUR AVAZU CTR
#   - À partir de l'échantillon working_sample.parquet
#   - Transformation de la colonne 'hour' (format Avazu YYMMDDHH)
#   - Sauvegarde d'un dataset enrichi : working_sample_fe
# ================================================================

import os
import pandas as pd

# ==============================
# 1. CONFIGURATION
# ==============================

# Dataset issu du sampling (run_sampling)
INPUT_DATA_PATH = "data/processed/working_sample.parquet"

# Dossiers / fichiers de sortie
OUTPUT_FE_PARQUET = "data/processed/working_sample_fe.parquet"
OUTPUT_FE_CSV = "data/processed/working_sample_fe.csv"

os.makedirs(os.path.dirname(OUTPUT_FE_PARQUET), exist_ok=True)


def run_feat_eng():
    # ==============================
    # 2. CHARGEMENT DES DONNÉES
    # ==============================
    print("\n📂 Chargement du dataset (échantillon après sampling)...")

    if not os.path.exists(INPUT_DATA_PATH):
        raise FileNotFoundError(f"❌ Fichier introuvable : {INPUT_DATA_PATH}")

    # On lit le parquet (plus léger que CSV)
    df = pd.read_parquet(INPUT_DATA_PATH)
    print(f"✔ Dataset chargé : {df.shape[0]:,} lignes × {df.shape[1]} colonnes\n")

    # ==============================
    # 3. FEATURE ENGINEERING : colonne 'hour' (format Avazu YYMMDDHH)
    # ==============================
    if "hour" in df.columns:
        print("⏱ Feature Engineering sur 'hour' (format Avazu YYMMDDHH)...")

        # S'assurer que c'est une string sur 8 caractères
        # Exemple : 14102212 -> "14102212"
        df["hour"] = df["hour"].astype(int).astype(str).str.zfill(8)

        #  - year  = "14"
        #  - month = "10"
        #  - day   = "22"
        #  - hour  = "12"
        df["year"] = df["hour"].str[0:2].astype(int)
        df["month"] = df["hour"].str[2:4].astype(int)
        df["day"] = df["hour"].str[4:6].astype(int)
        df["hour_of_day"] = df["hour"].str[6:8].astype(int)

        # Construire une vraie date (Pandas va interpréter %y → 2014 pour 14)
        df["date"] = pd.to_datetime(df["hour"], format="%y%m%d%H", errors="coerce")
        df["weekday"] = df["date"].dt.weekday  # 0 = lundi, 6 = dimanche

        # Nettoyage : on enlève les colonnes intermédiaires
        df.drop(columns=["hour", "date"], inplace=True)

        print("✨ Colonnes temporelles créées : year, month, day, hour_of_day, weekday\n")
    else:
        print("⚠️ Colonne 'hour' absente → aucune feature temporelle générée.\n")

    # ==============================
    # 4. SAUVEGARDE DU DATASET APRÈS FEATURE ENGINEERING
    # ==============================
    print("💾 Sauvegarde du dataset après Feature Engineering...")

    df.to_parquet(OUTPUT_FE_PARQUET, index=False)
    df.to_csv(OUTPUT_FE_CSV, index=False)

    print(f"✔ Parquet sauvegardé : {OUTPUT_FE_PARQUET}")
    print(f"✔ CSV sauvegardé     : {OUTPUT_FE_CSV}\n")

    print("=" * 80)
    print("🎯 FEATURE ENGINEERING TERMINÉ")
    print("=" * 80)
    print(f"📁 Dataset FE disponible dans :\n   - {OUTPUT_FE_PARQUET}\n   - {OUTPUT_FE_CSV}")
    print("=" * 80)

    return df


if __name__ == "__main__":
    run_feat_eng()
