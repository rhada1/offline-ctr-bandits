import os
import io
import logging
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

# =====================================================
#  CONFIGURATION GÉNÉRALE
# =====================================================

DATA_PATH = r"C:\Users\Dell\Desktop\code\code\Data\train.csv"
TARGET_COL = "click"
SAVE_DIR = "data/eda"

# Nombre max de modalités pour inclure une variable dans Cramér's V
MAX_CAT_CARDINALITY = 50

# Taille d'échantillon max pour Cramér's V
CRAMER_SAMPLE_SIZE = 50_000

# Taille max pour l'échantillon utilisé dans la Mutual Information
MI_SAMPLE_SIZE = 500_000  # ajuste si besoin (200_000, 300_000…)

os.makedirs(SAVE_DIR, exist_ok=True)

# =====================================================
# 🔔 CONFIGURATION LOGGING
# =====================================================

log_file_path = os.path.join(SAVE_DIR, "eda_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file_path, mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

log = logging.getLogger(__name__)
sns.set()  # style graphique par défaut


# =====================================================
# 🧮 FONCTION Cramér's V (corrélation catégorielle)
# =====================================================
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    if table.size == 0:
        return np.nan

    chi2, _, _, _ = chi2_contingency(table)
    n = table.sum().sum()
    r, k = table.shape

    if n == 0:
        return np.nan

    phi2 = chi2 / n
    phi2corr = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)

    denom = min((kcorr - 1), (rcorr - 1))
    if denom <= 0:
        return np.nan

    return np.sqrt(phi2corr / denom)


def main():
    # =====================================================
    # 📂 CHARGEMENT DES DONNÉES
    # =====================================================
    log.info("=== CHARGEMENT DES DONNÉES ===")

    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        log.error(f"Fichier introuvable : {DATA_PATH}")
        return

    log.info(f"Shape du dataset : {df.shape}")
    log.info(f"Colonnes disponibles : {df.columns.tolist()}")

    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    log.info("Infos du DataFrame :\n%s", info_str)

    # =====================================================
    # 🔍 VALEURS MANQUANTES
    # =====================================================
    log.info("=== VALEURS MANQUANTES ===")
    missing_values = df.isnull().sum()
    total_missing = missing_values.sum()

    if total_missing > 0:
        missing_nonzero = missing_values[missing_values > 0].sort_values(ascending=False)
        log.info("Valeurs manquantes par colonne (non nulles) :\n%s", missing_nonzero)
        missing_csv_path = os.path.join(SAVE_DIR, "missing_values.csv")
        missing_values.to_csv(missing_csv_path)
        log.info("Détails des valeurs manquantes sauvegardés dans %s", missing_csv_path)
    else:
        log.info("Aucune valeur manquante détectée.")

    # =====================================================
    # 📈 STATISTIQUES DESCRIPTIVES
    # =====================================================
    log.info("=== STATISTIQUES DESCRIPTIVES ===")
    summary = df.describe(include="all")
    summary_csv_path = os.path.join(SAVE_DIR, "df_describe.csv")
    summary.to_csv(summary_csv_path)
    log.info("Statistiques descriptives enregistrées dans %s", summary_csv_path)

    log.info("Aperçu des stats numériques :\n%s", df.describe().T.head())

    # =====================================================
    # 🔢 NOMBRE DE VALEURS UNIQUES
    # =====================================================
    log.info("=== NOMBRE DE VALEURS UNIQUES PAR COLONNE ===")
    nunique = df.nunique().sort_values()
    nunique_csv_path = os.path.join(SAVE_DIR, "nunique_per_column.csv")
    nunique.to_csv(nunique_csv_path)
    log.info("Nombre de valeurs uniques sauvegardé dans %s", nunique_csv_path)

    # =====================================================
    # 🎯 ANALYSE DE LA CIBLE
    # =====================================================
    log.info("=== ANALYSE DE LA CIBLE ===")

    if TARGET_COL in df.columns:
        target = df[TARGET_COL]
        class_counts = target.value_counts(dropna=False)
        class_percent = class_counts / len(df) * 100

        dist_target = pd.DataFrame({
            "Count": class_counts,
            "Percent (%)": class_percent.round(2)
        })

        target_dist_csv = os.path.join(SAVE_DIR, f"target_{TARGET_COL}_distribution.csv")
        dist_target.to_csv(target_dist_csv)

        if len(class_percent) > 1:
            ratio = class_percent.min() / class_percent.max()
            if ratio < 0.8:
                log.warning("Les classes sont déséquilibrées (ratio=%.3f).", ratio)
        else:
            log.warning("La cible ne contient qu'une seule classe présente.")

        plt.figure(figsize=(6, 4))
        sns.countplot(x=target)
        plt.title(f"Distribution de la cible '{TARGET_COL}'")
        plt.tight_layout()
        fig_target_path = os.path.join(SAVE_DIR, f"target_{TARGET_COL}_countplot.png")
        plt.savefig(fig_target_path)
        plt.close()
    else:
        log.warning("Colonne cible absente.")

    # =====================================================
    # 🧬 SÉPARATION NUMÉRIQUES / CATÉGORIELLES
    # =====================================================
    cat_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
    num_columns = df.select_dtypes(include=['number']).columns.tolist()

    if TARGET_COL in num_columns:
        num_columns.remove(TARGET_COL)
    if TARGET_COL in cat_columns:
        cat_columns.remove(TARGET_COL)

    # =====================================================
    # 🔥 CORRÉLATION NUMÉRIQUE (PEARSON)
    # =====================================================
    if len(num_columns) > 1:
        corr_num = df[num_columns].corr()
        corr_num_csv_path = os.path.join(SAVE_DIR, "numeric_correlation_matrix.csv")
        corr_num.to_csv(corr_num_csv_path)

        plt.figure(figsize=(12, 8))
        sns.heatmap(corr_num, annot=False, cmap="coolwarm")
        plt.title("Corrélation des variables numériques")
        plt.tight_layout()
        fig_corr_num_path = os.path.join(SAVE_DIR, "numeric_correlation_heatmap.png")
        plt.savefig(fig_corr_num_path)
        plt.close()

    # =====================================================
    # 🔗 CRAMÉR'S V (CATÉGORIELLES)
    # =====================================================
    if len(cat_columns) > 1:
        low_card_cat = [
            c for c in cat_columns
            if 1 < df[c].nunique() <= MAX_CAT_CARDINALITY
        ]

        if len(low_card_cat) > 1:
            if len(df) > CRAMER_SAMPLE_SIZE:
                df_cramer = df[low_card_cat].sample(CRAMER_SAMPLE_SIZE, random_state=42)
            else:
                df_cramer = df[low_card_cat]

            cramer_matrix = pd.DataFrame(
                np.eye(len(low_card_cat)),
                index=low_card_cat,
                columns=low_card_cat
            )

            for i, col1 in enumerate(low_card_cat):
                for j, col2 in enumerate(low_card_cat):
                    if j <= i:
                        continue
                    v = cramers_v(df_cramer[col1], df_cramer[col2])
                    cramer_matrix.loc[col1, col2] = v
                    cramer_matrix.loc[col2, col1] = v

            cramer_csv_path = os.path.join(SAVE_DIR, "cramers_v_matrix.csv")
            cramer_matrix.to_csv(cramer_csv_path)

            plt.figure(figsize=(12, 8))
            sns.heatmap(cramer_matrix, annot=False, cmap="Blues")
            plt.title("Matrice Cramér's V")
            plt.tight_layout()
            fig_cramer_path = os.path.join(SAVE_DIR, "cramers_v_heatmap.png")
            plt.savefig(fig_cramer_path)
            plt.close()

 

    log.info("=== MUTUAL INFORMATION AVEC LA CIBLE ===")
    if TARGET_COL in df.columns:
        # On enlève d'abord les NaN dans la cible
        not_null_mask = ~df[TARGET_COL].isnull()
        df_mi = df.loc[not_null_mask].copy()

        # Séparation X / y
        y_clean = df_mi[TARGET_COL]
        X_mi = df_mi.drop(columns=[TARGET_COL])

        # 🔹 ÉCHANTILLONNAGE AVANT ENCODAGE 🔹
        n_rows = len(X_mi)
        if n_rows > MI_SAMPLE_SIZE:
            log.info(
                "Dataset très grand pour la MI (%d lignes). On échantillonne %d lignes.",
                n_rows, MI_SAMPLE_SIZE
            )
            sample_idx = np.random.choice(n_rows, MI_SAMPLE_SIZE, replace=False)
            X_mi = X_mi.iloc[sample_idx]
            y_clean = y_clean.iloc[sample_idx]
        else:
            log.info("Mutual Information calculée sur toutes les lignes (%d).", n_rows)

        # On sépare les types sur X_mi seulement (déjà échantillonné)
        X_num = X_mi.select_dtypes(include=['number'])
        X_cat = X_mi.select_dtypes(include=['object', 'category'])

        # Construction de X_encoded sur l'échantillon uniquement
        X_encoded = pd.DataFrame(index=X_mi.index)

        # Numériques : remplissage des NaN par la médiane
        for col in X_num.columns:
            col_data = X_num[col].copy()
            col_data = col_data.fillna(col_data.median())
            X_encoded[col] = col_data

        # Catégorielles : LabelEncoding simple
        for col in X_cat.columns:
            col_data = X_cat[col].astype(str).fillna("MISSING")
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(col_data)

        # Calcul de la Mutual Information sur l'échantillon encodé
        mi_scores = mutual_info_classif(
            X_encoded, y_clean,
            discrete_features='auto',
            random_state=42
        )
        mi_series = pd.Series(mi_scores, index=X_encoded.columns).sort_values(ascending=False)

        mi_csv_path = os.path.join(SAVE_DIR, "mutual_information_with_target.csv")
        mi_series.to_csv(mi_csv_path, header=["MI_score"])

        top_k = mi_series.head(20)
        plt.figure(figsize=(8, 6))
        sns.barplot(x=top_k.values, y=top_k.index)
        plt.title("Top 20 variables par Mutual Information")
        plt.tight_layout()
        mi_fig_path = os.path.join(SAVE_DIR, "mutual_information_top20.png")
        plt.savefig(mi_fig_path)
        plt.close()
    else:
        log.warning("Impossible de calculer la Mutual Information : cible absente.")


if __name__ == "__main__":
    main()
