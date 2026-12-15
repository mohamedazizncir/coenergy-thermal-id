# coEnergy Assessment — compte rendu

- [Contexte & Objectif](#contexte--objectif)
- [Architecture générale du pipeline](#architecture-générale-du-pipeline)
- [Analyse exploratoire des données (EDA)](#analyse-exploratoire-des-données-eda)
  - [1. La sollicitation](#1-la-sollicitation)
  - [2. Les cibles et leurs relations physiques](#2-les-cibles-et-leurs-relations-physiques)
  - [3. Les réponses mesurées](#3-les-réponses-mesurées)
  - [4. Limite d'identifiabilité : deux bâtiments jumeaux](#4-limite-didentifiabilité--deux-bâtiments-jumeaux)
  - [5. Synthèse : du constat au choix de modélisation](#5-synthèse--du-constat-au-choix-de-modélisation)
- [Méthodologie & Traitement des données](#méthodologie--traitement-des-données)
- [Modélisation & Contrainte Physique](#modélisation--contrainte-physique)
- [Baselines](#baselines)
  - [1. Prédicteur Constant (Médiane)](#1-prédicteur-constant-médiane)
  - [2. Identification physique 1R1C](#2-identification-physique-1r1c)
  - [3. Régression Ridge](#3-régression-ridge)
  - [4. Gradient Boosting](#4-gradient-boosting)
- [ThermalNet — meilleur modèle](#thermalnet--meilleur-modèle)
  - [Courbe d'apprentissage](#courbe-dapprentissage)
  - [Comparaison des modèles (test)](#comparaison-des-modèles-test)
  - [Ablations](#ablations)
- [Étude d'identifiabilité](#étude-didentifiabilité)
- [Recommandations opérationnelles](#recommandations-opérationnelles)
- [Structure du projet](#structure-du-projet)
- [Comment exécuter le code](#comment-exécuter-le-code)

## Contexte & Objectif

À partir d'un essai de **8 h** sur un bâtiment — la température intérieure mesurée $T_{int}(t)$ et la puissance de chauffe injectée $U(t)$, échantillonnées toutes les 2 min (240 pas) — l'objectif est de prédire les 6 indicateurs thermiques intrinsèques du bâtiment :

- **HLC** (W/K) : coefficient de déperdition global.
- **Hb** (W/K) : décomposition du HLC entre l'extérieur ($HLC_{ext}$) et les espaces mitoyens ($HLC_{mit}$).
- **CDT** (h) : constantes de temps $\tau_b, \tau_n, \tau_\infty$ caractérisant l'inertie.

Puis d'établir **quels paramètres de sollicitation rendent chaque indicateur identifiable**. Le rapport complet et exécutable est le notebook `notebooks/report.ipynb` ; tout le code est dans le paquet `src/thermid/`.

## Architecture générale du pipeline

```mermaid
flowchart LR
    A["Drive coEnergy<br/>40 × batch_*.pt<br/>2 M simulations"] -->|build_cache| B["Cache NumPy<br/>memory-mapped"]
    B --> C["Découpage par fichier<br/>train · val · test"]
    C --> D["Modèle de capteur<br/>arrondi 0,1 °C"]
    D --> E["Canaux d'entrée<br/>ΔT · U · E(t) · ΔT/E"]
    D --> F["17 descripteurs physiques<br/>dont fit 1R1C"]
    E --> G["ThermalNet"]
    F --> G
    F --> H["Baselines<br/>1R1C · Ridge · GBM"]
    G --> I["Évaluation<br/>par famille"]
    H --> I
    I --> J["Étude<br/>d'identifiabilité"]
    J --> K["Recommandations<br/>de protocole"]
```

Le traitement est découpé en étapes indépendantes, chacune portée par un module et un script :

- **Ingestion** (`data.py`, `scripts/build_cache.py`) : les 40 pickles PyTorch (≈ 4 Go) sont convertis **une seule fois** en tableaux `.npy` contigus, lus ensuite en *memory-mapping* (chargement instantané, sous-échantillonnage sans tout charger en RAM). La température est stockée **brute**.
- **Modèle de capteur** (`features.sensor_model`) : l'arrondi à 0,1 °C imposé par l'énoncé (`round(decimals=1)`) est appliqué à la volée. Il devient un paramètre configurable, ce qui permet de mesurer son coût.
- **Features** (`features.py`) : canaux temporels pour le réseau et 17 descripteurs scalaires interprétables (échauffement, énergie injectée, identification 1R1C…).
- **Modèles** (`models.py`, `baselines.py`, `train.py`) : baselines classiques et réseau ThermalNet, entraînés à partir de configurations YAML (`configs/`).
- **Évaluation** (`metrics.py`) puis **identifiabilité** (`identifiability.py`) sur le jeu de test.

## Analyse exploratoire des données (EDA)

### 1. La sollicitation

Le générateur de sollicitation expose 12 paramètres, mais **8 sont constants** sur les 2 M de simulations (pas de chirp, pas de fluctuation, graine PRBS fixe) et `prbs_max_duration` vaut toujours exactement 2 × `prbs_min_duration`. Le protocole se résume donc à **3 degrés de liberté** :

| Paramètre | Plage | Sens physique |
|---|---|---|
| `max_power_wat` | 4 000 – 8 000 W | amplitude de l'excitation |
| `prbs_min_duration_hours` | 0 – 2 h | durée des créneaux ON/OFF (contenu fréquentiel) |
| `prbs_probability_on` | 0,4 – 1 | rapport cyclique (énergie injectée, part de relaxation) |

![Sollicitation](docs/figures/eda_solicitation.png)

Les trois paramètres sont tirés uniformément, mais leur traduction physique ne l'est pas : environ **40 % des essais sont un simple échelon de chauffe** (aucune commutation en 8 h).

**Analyse** : les paramètres de sollicitation sont **indépendants du bâtiment** (|ρ| < 0,01 avec toutes les cibles). Le jeu de données est donc une expérience randomisée : en regroupant les simulations par valeur d'un paramètre, la difficulté propre des bâtiments se moyenne, et l'effet du protocole sur l'erreur peut être lu **causalement**.

![Indépendance](docs/figures/eda_independence.png)

### 2. Les cibles et leurs relations physiques

![Cibles](docs/figures/eda_targets.png)

| Relation | Constat | Conséquence |
|---|---|---|
| $HLC = HLC_{ext} + HLC_{mit}$ | écart max 2·10⁻⁵ W/K | contrainte imposée par la tête du réseau |
| $\tau_n < \tau_\infty < \tau_b$ | vrai dans 100 % des cas | contrainte imposée par la tête du réseau |
| Capacité $C = \tau_b \cdot HLC$ | ≈ 30 kWh/K, CV 12 % (HLC : 20 %) | $\tau_b \approx C / HLC$ : HLC et τ sont liés |
| $\tau_\infty / \tau_b$ | 0,91 (P5–P95 : 0,87–0,94) | τ∞ quasi proportionnel à τb |
| τ médians vs durée de l'essai | τn 41 h, τb 138 h ≫ 8 h | régime permanent jamais atteint |

![Corrélations](docs/figures/eda_target_corr.png)

**Analyse** : le générateur de bâtiments fait surtout varier l'isolation, la capacité restant presque constante. Les familles sont donc fortement liées (corrélation log HLC ↔ τ ≈ −0,85), ce qui justifie **un seul réseau multi-sorties** à représentation partagée. À l'inverse, $HLC_{ext}$ et $HLC_{mit}$ sont décorrélés (ρ = 0,00) : leur répartition est une information nouvelle, et la plus difficile.

### 3. Les réponses mesurées

![Exemples](docs/figures/eda_examples.png)

- Toutes les simulations partent de **4,3 °C** ; l'échauffement médian n'est que d'environ **2,6 °C** en 8 h.
- À la résolution de 0,1 °C, une courbe complète ne prend qu'environ **25 valeurs distinctes** : l'information fine sur la dynamique lente est largement détruite par l'arrondi.
- Près de la moitié des courbes passent sous 4,3 °C : la température extérieure (météo du 2 mars, 8 h — `m03d02_h08`) évolue pendant l'essai. Ce forçage n'excite que le chemin extérieur du bâtiment : c'est la seule information qui distingue $HLC_{ext}$ de $HLC_{mit}$.

### 4. Limite d'identifiabilité : deux bâtiments jumeaux

Parmi les essais à puissance constante, nous avons cherché deux bâtiments dont les **mesures arrondies sont strictement identiques** mais dont le HLC diffère le plus possible.

![Jumeaux](docs/figures/eda_twins.png)

**Analyse** : deux bâtiments à 261 W/K et 172 W/K (τb = 121 h et 187 h) produisent exactement la même mesure pendant 8 h ; l'écart brut entre leurs courbes ne dépasse jamais 0,004 °C. Le problème inverse est **mal posé** : une partie de l'erreur est fixée par le protocole et le capteur, et aucun modèle ne peut la réduire. Les métriques doivent être lues à cette aune, et c'est ce qui donne tout son intérêt à l'étude d'identifiabilité.

### 5. Synthèse : du constat au choix de modélisation

| Constat EDA | Choix de conception |
|---|---|
| Contraintes physiques exactes (somme, ordre, positivité) | tête physique qui les garantit par construction |
| Cibles positives, asymétriques, d'échelles différentes | perte en log, standardisée par indicateur |
| Familles fortement corrélées ($\tau_b \approx C/HLC$) | un réseau multi-sorties à représentation partagée |
| Information répartie sur toute la fenêtre de 8 h | convolutions dilatées (champ réceptif ≥ 240 pas) + BiGRU |
| Bilan d'énergie au cœur de la physique | canaux $E(t) = \int U\,dt$ et $\Delta T / E$ en entrée |
| Quantification 0,1 °C, problème mal posé | incertitude prédite + études capteur et durée d'essai |
| Protocole randomisé, 3 paramètres actifs | étude d'identifiabilité causale par paramètre |

## Méthodologie & Traitement des données

Nous disposons de 2 000 000 de simulations réparties en 40 fichiers de 50 000. Le découpage se fait **par fichier**, afin qu'aucune simulation ne soit partagée entre ensembles :

- **80 %** pour l'entraînement (`train`, fichiers 1 à 32, 1,6 M)
- **10 %** pour la validation (`val`, fichiers 33 à 36) : early stopping et sélection
- **10 %** pour le test (`test`, fichiers 37 à 40) : utilisé une seule fois

**Normalisation des cibles** : les indicateurs sont strictement positifs et asymétriques. Le réseau travaille en espace logarithmique, chaque indicateur étant standardisé :

$$z_k = \frac{\log y_k - \mu_k}{\sigma_k}$$

Une erreur en log est une erreur **relative**, ce qui rend les six indicateurs comparables malgré leurs échelles (W/K et heures). Les entrées sont standardisées canal par canal.

> **Note importante** : toutes les statistiques de normalisation ($\mu_k$, $\sigma_k$, moyennes des canaux et des descripteurs) sont calculées **uniquement sur le jeu d'entraînement**, puis appliquées telles quelles à la validation et au test, pour éviter toute fuite d'information.

## Modélisation & Contrainte Physique

Le modèle prédit les 6 indicateurs simultanément. Plutôt que de laisser le réseau apprendre les relations physiques, elles sont **imposées par construction** dans la tête de sortie, qui transforme 5 sorties libres $q$ en 6 indicateurs :

- **Hb** : $HLC = e^{q_0}$, $HLC_{ext} = \sigma(q_1) \cdot HLC$, $HLC_{mit} = HLC - HLC_{ext}$
- **CDT** : $\tau_n = e^{q_2}$, $\tau_\infty = \tau_n + e^{q_3}$, $\tau_b = \tau_\infty + e^{q_4}$

**Contrainte physique majeure** : $HLC = \sum Hb$ est donc satisfaite exactement, de même que la positivité et l'ordre $\tau_n < \tau_\infty < \tau_b$, **pour n'importe quelle valeur des poids** (vérifié par les tests unitaires). Le taux de violation mesuré sur le test est de 0 %.

**Perte** : erreur quadratique sur les cibles standardisées, où chaque **famille** (HLC, Hb, CDT) pèse 1/3. Une seconde tête prédit l'incertitude σ de chaque indicateur par vraisemblance gaussienne sur les résidus détachés : elle apprend sa propre erreur sans dégrader la précision.

## Baselines

Quatre baselines, de la plus simple à la plus forte, servent de référence. Toutes sont ajustées en espace logarithmique sur 400 000 simulations d'entraînement.

### 1. Prédicteur Constant (Médiane)

Prédit la médiane du jeu d'entraînement pour toutes les simulations. C'est le plancher à battre (R² = 0).

_(résultats du test : en cours de calcul)_

### 2. Identification physique 1R1C

Pour chaque simulation, un modèle thermique à une résistance et une capacité, $C\,\dot T = -H\,(T - T_{ref}) + U$, est identifié par moindres carrés (forme fermée vectorisée sur toutes les simulations). Les estimations $H$, $C$ et $\tau = C/H$ sont ensuite calibrées par une régression log-log. Cette baseline montre ce qu'une identification physique classique obtient en 8 h.

_(résultats du test : en cours de calcul)_

### 3. Régression Ridge

Régression linéaire régularisée sur les 17 descripteurs physiques et leurs logarithmes.

_(résultats du test : en cours de calcul)_

### 4. Gradient Boosting

Un `HistGradientBoostingRegressor` par indicateur sur les 17 mêmes descripteurs : la meilleure approche « descripteurs + apprentissage classique ».

_(résultats du test : en cours de calcul)_

## ThermalNet — meilleur modèle

```mermaid
flowchart LR
    X["4 canaux × 240 pas"] --> S["Conv1d k=5"]
    S --> R["6 blocs résiduels dilatés<br/>d = 1 → 32"]
    R --> G["BiGRU"]
    G --> P["Pooling<br/>moyenne · max · dernier · attention"]
    Z["17 descripteurs physiques"] --> M["MLP"]
    P --> M
    M --> H["Tête physique<br/>6 indicateurs"]
    M --> V["Tête d'incertitude<br/>σ par indicateur"]
```

Choix d'architecture :

- **Canaux physiques en entrée** : en plus de $\Delta T = T - T_0$ et $U$, le réseau reçoit l'énergie cumulée $E(t)$ et le gain apparent $\Delta T / E$ (°C/kWh), proxys directs de l'inverse de la capacité aux temps courts et de l'inverse du HLC aux temps longs.
- **6 blocs résiduels à dilatation doublante (1 → 32)** : champ réceptif de 253 pas, soit toute la fenêtre de 8 h, avec 64 canaux seulement.
- **BiGRU** sur la séquence sous-échantillonnée (×2) : agrège l'histoire complète dans les deux sens, utile pour les constantes de temps longues.
- **Pooling moyenne + max + dernier pas + attention** : résumé global robuste, l'état final et les instants les plus informatifs.
- **Fusion avec les 17 descripteurs physiques** : le réseau combine la représentation apprise et les grandeurs physiques interprétables.

Entraînement : AdamW, OneCycle (lr max 2·10⁻³), batch 512, précision mixte, early stopping sur la validation, 1,6 M simulations, GPU T4 (Kaggle), environ 3,5 min par époque.

_(résultats du test : en cours de calcul)_

### Courbe d'apprentissage

_(figure générée à la fin de l'entraînement)_

### Comparaison des modèles (test)

_(tableau complété avec les résultats sur les 200 000 simulations de test)_

### Ablations

Chaque ablation est entraînée sur 400 000 simulations avec **une seule modification** par rapport à la configuration de base (`configs/ablations/`) : sans BiGRU, sans descripteurs physiques, capteur idéal, capteur 0,01 °C, essai de 2 h, 4 h et 6 h.

_(résultats en cours de calcul)_

## Étude d'identifiabilité

L'étude porte sur les 200 000 simulations de test et les 3 paramètres actifs :

- **Courbes de sensibilité** : erreur de chaque famille par décile de chaque paramètre, avec intervalle de confiance à 95 % (bootstrap).
- **Importance** : un gradient boosting apprend $\log(\text{erreur}) = f(\text{protocole})$ ; l'importance par permutation donne la part d'erreur due à chaque paramètre.
- **Compromis HLC ↔ constantes de temps** : l'espace des protocoles est découpé en cellules, chacune étant un protocole type ; le front de Pareto donne les meilleurs compromis.
- **Leviers hors protocole** : résolution du capteur et durée de l'essai.

Premier résultat, obtenu avec la baseline gradient boosting (essai préliminaire : 200 000 simulations d'entraînement, test sur le fichier 18) : **la résolution du capteur est un levier de premier ordre**.

| Capteur | R² HLC | R² HLC_ext | R² HLC_mit | R² τ_b | R² τ_n | R² τ_inf |
|---|---|---|---|---|---|---|
| 0,1 °C (énoncé) | 0.059 | 0.093 | 0.031 | 0.247 | 0.121 | 0.255 |
| 0,01 °C | 0.218 | 0.381 | 0.039 | 0.316 | 0.283 | 0.322 |
| idéal (non arrondi) | 0.205 | 0.388 | 0.054 | 0.308 | 0.285 | 0.310 |

**Analyse** : passer de 0,1 °C à 0,01 °C multiplie le R² du HLC et de $HLC_{ext}$ par environ 4, et une résolution plus fine n'apporte plus rien. $HLC_{mit}$ reste non identifiable quel que soit le capteur, faute d'un forçage qui excite le chemin mitoyen séparément.

_(analyse complète en cours de calcul)_

## Recommandations opérationnelles

_(rédigées à partir des résultats)_

## Structure du projet

```
.
├── src/thermid/
│   ├── util_assessement.py     # Loader fourni par coEnergy (inchangé)
│   ├── data.py                 # Cache NumPy, chargement memory-mapped, découpage par fichier
│   ├── features.py             # Modèle de capteur, canaux d'entrée, descripteurs, fit 1R1C
│   ├── eda.py                  # Fonctions d'analyse exploratoire
│   ├── models.py               # ThermalNet, tête physique
│   ├── metrics.py              # Perte log-standardisée, métriques par famille
│   ├── train.py                # Configuration, entraînement, inférence, checkpoints
│   ├── baselines.py            # Constante, 1R1C, Ridge, Gradient Boosting
│   ├── identifiability.py      # Sensibilité, importance, cellules de protocole, Pareto
│   └── plots.py                # Figures
├── scripts/                    # Points d'entrée en ligne de commande
├── configs/
│   ├── final.yaml              # Modèle final
│   └── ablations/              # Une modification à la fois
├── notebooks/
│   ├── report.ipynb            # Rapport exécutable
│   └── kaggle_train.ipynb      # Exécution GPU sur Kaggle
├── tests/                      # Tests unitaires (sans données)
├── docs/figures/               # Figures du README
├── artifacts/                  # Métriques, historiques, poids du modèle final
├── data/                       # Batchs bruts et cache - non versionné
├── pyproject.toml
└── uv.lock
```

## Comment exécuter le code

Le projet utilise `uv` pour gérer l'environnement (versions figées dans `uv.lock`). Voici les commandes pour lancer les différentes étapes :

```bash
# 1. Installer les dépendances
uv sync

# 2. Télécharger les données et construire le cache
uv run python scripts/download_data.py          # 40 batchs depuis le Drive coEnergy (≈ 4 Go)
uv run python scripts/build_cache.py            # Cache NumPy (≈ 1 min)

# 3. Lancer les baselines
uv run python scripts/run_baselines.py

# 4. Entraîner le modèle final et l'évaluer sur le test
uv run python scripts/train.py --config configs/final.yaml

# 5. Lancer l'étude d'identifiabilité
uv run python scripts/identifiability.py --run artifacts/runs/final

# 6. Ouvrir le rapport
uv run jupyter lab notebooks/report.ipynb

# Tests et qualité du code
uv run pytest
uv run ruff check .
```

Les hyperparamètres (taux d'apprentissage, taille de batch, nombre d'époques, architecture, résolution du capteur, durée d'essai) se modifient dans les fichiers de `configs/`. Sans GPU local, le notebook `notebooks/kaggle_train.ipynb` exécute toute la chaîne sur un GPU Kaggle et produit `artifacts.zip`.
