# =====================================================================
# data_sampling.py - VERSION FINALE
# =====================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys
import warnings
warnings.filterwarnings('ignore')

def run_sampling():
    # =====================================================================
    # CONFIGURATION
    # =====================================================================
    DATA_DIR = r"C:\Users\Dell\Desktop\code\code\Data"
    OUTPUT_DIR = "data/processed"
    FULL_DATA_FILE = os.path.join(DATA_DIR, "train.csv")

    SAMPLE_SIZE = 5_000_000           # Taille de l'échantillon
    TARGET_COL = 'click'              # Reward
    ACTION_COL = 'banner_pos'         # Action (bandit)
    RANDOM_STATE = 42

    # =====================================================================
    # VÉRIFICATIONS PRÉLIMINAIRES
    # =====================================================================
    print("\n" + "="*70)
    print("VÉRIFICATION DU SETUP")
    print("="*70)

    if not os.path.exists(FULL_DATA_FILE):
        print(f"❌ ERREUR: Fichier introuvable : {FULL_DATA_FILE}")
        sys.exit(1)
    print(f"✓ Fichier source trouvé: {FULL_DATA_FILE}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✓ Répertoire de sortie : {OUTPUT_DIR}")

    # =====================================================================
    # CHARGEMENT AVEC CACHE PARQUET
    # =====================================================================
    print("\n" + "="*70)
    print("CHARGEMENT DES DONNÉES")
    print("="*70)

    PARQUET_CACHE = os.path.join(OUTPUT_DIR, "full_data_optimized.parquet")

    try:
        print("Lecture du cache Parquet...")
        df_full = pd.read_parquet(PARQUET_CACHE)
        print(f"✓ Cache chargé ({len(df_full):,} lignes)")
    except FileNotFoundError:
        print("Cache introuvable → Lecture du CSV (peut prendre un moment)...\n")
        df_full = pd.read_csv(FULL_DATA_FILE)
        print(f"✓ CSV chargé : {df_full.shape[0]:,} lignes")

        # =====================================================================
        # OPTIMISATION MÉMOIRE
        # =====================================================================
        print("\nOptimisation mémoire...")
        before = df_full.memory_usage(deep=True).sum() / 1024**2

        # Downcast selon les colonnes connues du dataset Avazu
        for col in df_full.select_dtypes(include=['int64']).columns:
            if col == 'id':
                df_full[col] = df_full[col].astype('int32')
            elif col == 'click':
                df_full[col] = df_full[col].astype('int8')
            elif col in ['C1', 'C15', 'C16', 'C18', 'C19', 'C21']:
                df_full[col] = df_full[col].astype('int16')
            elif col in ['hour', 'banner_pos', 'C14', 'C17', 'C20']:
                df_full[col] = df_full[col].astype('int32')

        # Convertir object → category
        for col in df_full.select_dtypes(include=['object']).columns:
            df_full[col] = df_full[col].astype('category')

        after = df_full.memory_usage(deep=True).sum() / 1024**2
        print(f"💾 Mémoire : {before:.1f} MB → {after:.1f} MB "
              f"({(1-after/before)*100:.1f}% économisés)")

        # Sauvegarde du cache parquet compressé
        df_full.to_parquet(PARQUET_CACHE,
                           engine='pyarrow',
                           index=False,
                           compression='snappy')
        print(f"✓ Cache Parquet créé : {PARQUET_CACHE}")

    # =====================================================================
    # VÉRIFICATION DES COLONNES CLEFS
    # =====================================================================
    print("\n" + "="*70)
    print("VÉRIFICATION DES COLONNES ESSENTIELLES")
    print("="*70)

    required_cols = [TARGET_COL, ACTION_COL]
    missing = [c for c in required_cols if c not in df_full.columns]

    if missing:
        print(f"❌ Colonnes manquantes : {missing}")
        sys.exit(1)

    print(f"✓ Colonnes présentes : click (reward), banner_pos (action)")

    # =====================================================================
    # RAPPORT PRÉ-SAMPLING
    # =====================================================================
    print("\n" + "="*70)
    print("RAPPORT COMPLET (DATASET ORIGINAL)")
    print("="*70)

    ctr_before = df_full[TARGET_COL].mean()
    n_actions_before = df_full[ACTION_COL].nunique()

    print(f"Lignes : {len(df_full):,}")
    print(f"Colonnes : {df_full.shape[1]}")
    print(f"CTR global : {ctr_before*100:.4f}%")
    print(f"Actions uniques (banner_pos) : {n_actions_before:,}\n")

    # =====================================================================
    # ÉCHANTILLON STRATIFIÉ SUR CLICK
    # =====================================================================
    print("\n" + "="*70)
    print("CRÉATION ÉCHANTILLON STRATIFIÉ (5M lignes)")
    print("="*70)

    if len(df_full) > SAMPLE_SIZE:
        df_sample, _ = train_test_split(
            df_full,
            train_size=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            stratify=df_full[TARGET_COL]
        )
    else:
        df_sample = df_full.copy()

    print(f"✓ Échantillon obtenu : {len(df_sample):,} lignes")

    # =====================================================================
    # RAPPORT POST-SAMPLING
    # =====================================================================
    print("\n" + "="*70)
    print("RAPPORT POST-ÉCHANTILLONNAGE")
    print("="*70)

    ctr_after = df_sample[TARGET_COL].mean()
    ctr_preservation = (ctr_after - ctr_before) / ctr_before * 100

    n_actions_after = df_sample[ACTION_COL].nunique()

    print(f"CTR avant : {ctr_before*100:.4f}%")
    print(f"CTR après : {ctr_after*100:.4f}%")
    print(f"Préservation CTR : {100 + ctr_preservation:.2f}% "
          f"{'✓' if abs(ctr_preservation) < 5 else '⚠️'}")

    print(f"\nActions (banner_pos) uniques :")
    print(f"Avant : {n_actions_before:,}")
    print(f"Après : {n_actions_after:,}")
    print(f"Préservation des actions : {(n_actions_after/n_actions_before*100):.1f}%")

    # =====================================================================
    # SAUVEGARDE
    # =====================================================================
    print("\n" + "="*70)
    print("SAUVEGARDE DES FICHIERS")
    print("="*70)

    SAMPLE_PARQUET = os.path.join(OUTPUT_DIR, "working_sample.parquet")
    df_sample.to_parquet(SAMPLE_PARQUET,
                         index=False,
                         engine='pyarrow',
                         compression='snappy')

    SAMPLE_CSV = os.path.join(OUTPUT_DIR, "working_sample.csv")
    df_sample.to_csv(SAMPLE_CSV, index=False)

    print(f"✓ Parquet sample : {SAMPLE_PARQUET}")
    print(f"✓ CSV sample     : {SAMPLE_CSV}")

    # =====================================================================
    # RÉSUMÉ FINAL
    # =====================================================================
    print("\n" + "="*70)
    print("RÉSUMÉ FINAL")
    print("="*70)

    print(f"CTR préservé (<5% variation) : {abs(ctr_preservation) < 5}")
    print(f"Actions banner_pos préservées : {(n_actions_after/n_actions_before*100):.1f}%")
    print(f"Taille réduite : {(1 - len(df_sample)/len(df_full))*100:.1f}%")

    print("\nProchaines étapes :")
    print("  1️⃣  Charger working_sample.parquet")
    print("  2️⃣  Construire contexte, action_index, reward")
    print("  3️⃣  Créer dataset bandit offline")
    print("  4️⃣  Entraîner modèles bandits (Q, policy…)")

    print("\n" + "="*70)
    print("PIPELINE TERMINÉ AVEC SUCCÈS 🎉")
    print("="*70)

    return df_sample


if __name__ == "__main__":
    df = run_sampling()
