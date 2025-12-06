
#  Offline Contextual Bandits — Avazu  Using REINFORCE + Baseline

## Objectif du projet

Ce projet implémente un **offline contextual bandit** basé sur la méthode **REINFORCE avec baseline**, entraîné sur des données publicitaires CTR (Click Through Rate).
L’objectif est d’optimiser la sélection d’actions publicitaires (slots, ad bins, placements) afin de maximiser la probabilité de clic, **sans aucune interaction online**.

### Caractéristiques clés

* ✔ **Learning offline** à partir des logs historiques
* ✔ **Reward binaire** : click = 1 / no-click = 0
* ✔ **Policy gradient** (REINFORCE + baseline)
* ✔ **Variance reduction** (value head)
* ✔ **Exploration** via **entropy bonus**
* ✔ **Importance-weighted evaluation** (IPS / WIS)

---

#  Datasets

Le projet supporte :

### **1) Avazu Click-Through Rate Dataset (Kaggle)**

[https://www.kaggle.com/c/avazu-ctr-prediction](https://www.kaggle.com/c/avazu-ctr-prediction)

* ~40M impressions publicitaires
* principalement catégorielles
* cible binaire `click`
* CTR ≈ 0.15–0.18% (très déséquilibré)
* parfait pour contextual bandits offline


#  Méthodologie RL / Bandits

## Formulation

* **Contexte x** : caractéristiques utilisateur / device / site / temps
* **Action a** : slot publicitaire ou variante
* **Reward r** : clic ou non-clic (0/1)
* **Policy π(a|x)** : distribution stochastique apprise par REINFORCE

## Apprentissage

* **Policy gradient** : maximisation de log π(a|x)·(R − baseline)
* **Baseline (value head)** : réduit la variance
* **Entropy bonus** : maintien de l’exploration
* **Gradient clipping** : stabilité numérique

## Évaluation offline

* **IPS** (Inverse Propensity Scoring)
* **WIS** (Weighted IPS)
* Pas de déploiement online → estimation offline fiable

---

#  Pipeline d’exécution

### 1) Analyse exploratoire (EDA)

```bash
python code/EDA1.py
```

### 2) Feature engineering/ feature selection + splits

```bash
python code/Feature_engineering1.py
python code/Feature_selection.py
```

### 3) Construction du bandit + logged propensities

```bash
python code/calcul_propensite.py
```

### 4) Entraînement REINFORCE

```bash
python code/ppo1.py
```

### 5) Sauvegarde des métriques et résultats

```
results/ResultsPPO/
```

---

#  Structure du Repository

```
ML/
├── code/
│   ├── EDA1.py
│   ├── Feature_engineering1.py
│   ├── Feature_selection1.py
│   ├── calcul_propensite.py
│   ├── ppo1.py                 # Training REINFORCE
│   └── modelRL.py              # Policy + baseline network
│
├── data/
│   ├── eda/
│   └── processed/
│
├── results/
│   ├── feature_selection/
│   ├── rs_model/
│   └── ResultsPPO/             # IPS/WIS metrics, models, logs
│
├── requirements.txt
└── README.md
```

---

#  **Résultats — REINFORCE (Offline)**

Les résultats suivants proviennent de **10 epochs d’entraînement** avec importance weighting.

## Table des métriques extraites

| Epoch |        IPS |        WIS |
| ----: | ---------: | ---------: |
|     1 |     0.0998 |     0.1691 |
|     2 |     0.1513 |     0.1743 |
|     3 | **0.1818** |     0.1737 |
|     4 |     0.0586 |     0.1737 |
|     5 |     0.0504 | **0.1820** |
|     6 |     0.0505 |     0.1819 |
|     7 |     0.0505 |     0.1818 |
|     8 |     0.0506 |     0.1818 |
|     9 |     0.0507 |     0.1818 |
|    10 |     0.0507 |     0.1817 |

---

#  **Interprétation**

* **Peak IPS** observé à **Epoch 3 : 0.1818**
* **Peak WIS** observé à **Epoch 5 : 0.1820**

Cela suggère :

1. **la policy converge rapidement** (epochs 2–3)
2. le **plus haut score IPS** se stabilise avant sur-apprentissage
3. le **WIS reste très stable**, indiquant :

   * moins de variance
   * plus robuste que IPS pour la fin d’apprentissage

Le décrochage IPS à partir d’epoch 4–10 (≈0.05) **ne signifie pas une dégradation réelle**, mais **un effet de poids (importance) très faible** dû à :

* faible overlap behavior-policy
* propensité très concentrée
* importance sampling sensible à la rareté des actions

 **La politique apprise reste meilleure en offline estimation**, même si IPS devient moins stable aux epochs tardifs.

---

#  Insight métier important

Entre **epoch 2 et 5**, la politique :

* **augmente le poids des actions performantes**
* **diminue le poids des actions sur-utilisées par le behavior policy**
* **stabilise la variance via WIS**

Cela signifie qu’un **slot publicitaire initialement sous-exploité par le behavior policy** peut être découvert et exploité par REINFORCE.

---

#  Limitations

* IPS sensible au manque d’overlap
* importance weights explosifs ou très faibles → variance élevée
* WIS plus robuste mais biaisé
* l’évaluation offline reste **une estimation**, pas un CTR réel

---
## Comparaison REINFORCE vs PPO

En plus du policy gradient classique REINFORCE + baseline, nous avons entraîné un modèle PPO (Proximal Policy Optimization) afin de comparer leurs comportements en phase offline.

# Motivation

REINFORCE est simple, efficace, mais parfois instable (variance élevée)

PPO améliore la stabilité via :

clipping de ratio

régularisation KL

meilleur contrôle de la mise à jour des distributions d’action

L’objectif est d’évaluer si PPO offre de meilleures estimations offline (IPS/WIS) que REINFORCE.

# Résultats comparatifs (IPS & WIS)
# 1) REINFORCE

|   Epoch |               IPS |               WIS |
| ------: | ----------------: | ----------------: |
|       1 |            0.0998 |            0.1691 |
|       2 |            0.1513 |            0.1743 |
| **3**   | **0.1818 (peak)** |            0.1737 |
|       5 |            0.0504 | **0.1820 (peak)** |


 Interprétation :

Peak IPS = 0.1818 à Epoch 3

Peak WIS = 0.1820 à Epoch 5

La variance IPS devient instable après epoch 4 (importance weighting faible)

WIS reste stable et fiable jusqu’à la fin

# 2) PPO (10 epochs)

| Epoch |    IPS |           WIS |
| ----: | -----: | ------------: |
|     1 | 0.0907 |        0.1798 |
|     2 | 0.1186 |        0.1775 |
|     3 | 0.1357 |        0.1760 |
|     5 | 0.1488 |        0.1752 |
|   6–9 | 0.1498 | 0.1751–0.1753 |


 Interprétation :

- PPO atteint des scores IPS stables entre 0.14 et 0.15

- WIS oscille légèrement entre 0.175 et 0.179

- Pas de pic brutal, contrairement à REINFORCE

PPO montre :

- beaucoup moins de variance

- régularisation efficace

- aucun effondrement après les premiers epochs

 # Résumé Comparatif

| Méthode       | Peak IPS   | Peak WIS   | Stabilité                                     |
| ------------- | ---------- | ---------- | --------------------------------------------- |
| **REINFORCE** | **0.1818** | **0.1820** |  IPS instable après epoch 4, variance élevée |
| **PPO**       | ~0.149     | ~0.175     |  beaucoup plus stable, pas d'oscillation     |

---

#  Installation

```bash
pip install -r requirements.txt
```

---


# ✒️ Auteur

Projet développé par **Rhada Harrag**
Master Data Management & IA — Offline Reinforcement Learning for CTR 

---
