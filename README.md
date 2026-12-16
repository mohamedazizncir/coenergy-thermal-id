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
  - [1. Sensibilité de chaque famille aux paramètres](#1-sensibilité-de-chaque-famille-aux-paramètres)
  - [2. Importance des paramètres](#2-importance-des-paramètres)
  - [3. Compromis HLC ↔ constantes de temps](#3-compromis-hlc--constantes-de-temps)
  - [4. Leviers hors protocole : capteur et durée de l'essai](#4-leviers-hors-protocole--capteur-et-durée-de-lessai)
- [Recommandations opérationnelles](#recommandations-opérationnelles)
- [Limites & pistes d'amélioration](#limites--pistes-damélioration)
- [Structure du projet](#structure-du-projet)
- [Comment exécuter le code](#comment-exécuter-le-code)

## Contexte & Objectif

À partir d'un essai de **8 h** sur un bâtiment — la température intérieure mesurée $T_{int}(t)$ et la puissance de chauffe injectée $U(t)$, échantillonnées toutes les 2 min (240 pas) — l'objectif est de prédire les 6 indicateurs thermiques intrinsèques du bâtiment :

- **HLC** (W/K) : coefficient de déperdition global.
- **Hb** (W/K) : décomposition du HLC entre l'extérieur ($HLC_{ext}$) et les espaces mitoyens ($HLC_{mit}$).
- **CDT** (h) : constantes de temps $\tau_b, \tau_n, \tau_\infty$ caractérisant l'inertie.

Puis d'établir **quels paramètres de sollicitation rendent chaque indicateur identifiable**.

**Résultats principaux** (200 000 simulations de test) :

- **ThermalNet** atteint un R² de **0,43** sur le HLC (MAPE 12,2 %), **0,73** sur $HLC_{ext}$ et **0,47** sur les constantes de temps, contre 0,06, 0,10 et 0,26 pour le meilleur modèle classique ; 0 % de violation des contraintes physiques et une incertitude calibrée (couverture 95,5–96,2 % pour 95 %).
- **Le capteur et la durée de l'essai sont les leviers dominants** : un capteur à 0,01 °C améliore le R² du HLC de +32 % ; un essai de 2 h le rend inexploitable.
- **Parmi les paramètres de sollicitation**, seule l'énergie injectée compte vraiment (probabilité ON ≥ 0,65, créneaux ≥ 0,5 h) ; la puissance est sans effet. $HLC_{mit}$ n'est identifiable avec aucun réglage. Le rapport complet et exécutable est le notebook `notebooks/report.ipynb` ; tout le code est dans le paquet `src/thermid/`.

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

Quatre baselines, de la plus simple à la plus forte, servent de référence. Toutes sont ajustées en espace logarithmique sur 400 000 simulations d'entraînement et évaluées sur les **200 000 simulations de test** (fichiers 37 à 40), comme le modèle final.

### 1. Prédicteur Constant (Médiane)

Prédit la médiane du jeu d'entraînement pour toutes les simulations. C'est le plancher à battre : toute méthode qui ne fait pas mieux n'a rien extrait de la mesure.

| Test | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| MAE (W/K · h) | 35.153 | 28.622 | 22.341 | 27.574 | 7.396 | 25.444 |
| MAPE (%) | 17.188 | 29.594 | 22.259 | 19.191 | 17.256 | 19.595 |
| R² | 0.000 | 0.000 | -0.009 | -0.026 | -0.026 | -0.026 |

La MAPE de ce prédicteur mesure la **difficulté intrinsèque** de chaque indicateur : $HLC_{ext}$ est le plus dispersé (≈ 30 %). Le R² légèrement négatif des τ vient de l'écart entre médiane et moyenne pour des distributions asymétriques.

### 2. Identification physique 1R1C

Pour chaque simulation, un modèle thermique à une résistance et une capacité, $C\,\dot T = -H\,(T - T_{ref}) + U$, est identifié par moindres carrés (forme fermée vectorisée sur toutes les simulations). Les estimations $H$, $C$ et $\tau = C/H$ sont ensuite calibrées par une régression log-log.

| Test | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| MAE (W/K · h) | 35.297 | 28.840 | 22.275 | 27.315 | 7.374 | 25.177 |
| MAPE (%) | 16.931 | 28.416 | 22.001 | 19.206 | 17.430 | 19.579 |
| R² | -0.010 | -0.023 | -0.010 | 0.006 | -0.001 | 0.008 |

**Analyse** : l'identification physique classique ne fait **pas mieux que la médiane**. En 8 h, avec des constantes de temps de 40 à 140 h et une mesure arrondie à 0,1 °C, la courbe ne contient pas assez d'information pour qu'un ajustement direct converge vers les vraies valeurs : c'est précisément ce qui motive une approche par apprentissage.

### 3. Régression Ridge

Régression linéaire régularisée sur les 17 descripteurs physiques et leurs logarithmes.

| Test | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| MAE (W/K · h) | 34.481 | 27.950 | 21.816 | 24.751 | 7.093 | 22.740 |
| MAPE (%) | 16.528 | 27.511 | 21.529 | 17.261 | 16.725 | 17.531 |
| R² | 0.032 | 0.025 | 0.028 | 0.177 | 0.071 | 0.183 |

### 4. Gradient Boosting

Un `HistGradientBoostingRegressor` par indicateur sur les 17 mêmes descripteurs : la meilleure approche « descripteurs + apprentissage classique ».

| Test | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| MAE (W/K · h) | 33.805 | 26.658 | 21.712 | 23.454 | 6.856 | 21.508 |
| MAPE (%) | 16.192 | 26.200 | 21.426 | 16.317 | 16.145 | 16.539 |
| R² | 0.064 | 0.097 | 0.036 | 0.258 | 0.129 | 0.267 |

**Analyse** : les descripteurs captent une partie des constantes de temps (R² ≈ 0,26 pour τ_b et τ_∞) mais presque rien du HLC (0,06). Résumer la courbe en quelques scalaires perd l'essentiel de l'information utile au HLC, qui est répartie sur toute la dynamique.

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
- **BiGRU** sur la séquence sous-échantillonnée (×2) : agrège l'histoire complète dans les deux sens.
- **Pooling moyenne + max + dernier pas + attention** : résumé global robuste, l'état final et les instants les plus informatifs.
- **Fusion avec les 17 descripteurs physiques** : le réseau combine la représentation apprise et les grandeurs physiques interprétables.
- **Taille** : 264 000 paramètres seulement (≈ 1 Mo).

Entraînement : AdamW, OneCycle (lr max 2·10⁻³), batch 512, précision mixte, 10 époques sur 1,6 M simulations, GPU T4 (Kaggle), 3,4 min par époque (34 min au total).

| Test | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| MAE (W/K · h) | **26.030** | **13.485** | **21.101** | **19.838** | **5.347** | **18.325** |
| MAPE (%) | **12.243** | **13.150** | **20.858** | **13.726** | **12.515** | **14.010** |
| R² | **0.427** | **0.725** | **0.088** | **0.466** | **0.460** | **0.466** |

Par famille (comme demandé par l'énoncé) :

| Famille | MAPE (%) | MedAPE (%) | P90 APE (%) | R² | Gain MAE vs constante |
|---|---|---|---|---|---|
| HLC | 12.243 | 10.287 | 24.671 | 0.427 | −26 % |
| Hb | 17.004 | 13.804 | 34.402 | 0.406 | −29 % |
| CDT | 13.417 | 11.306 | 27.467 | 0.464 | −28 % |

**Contraintes physiques** : 0 % de violation sur les 200 000 simulations ($HLC = HLC_{ext} + HLC_{mit}$, positivité, $\tau_n < \tau_\infty < \tau_b$).

![Prédit vs vrai](docs/figures/results_pred_vs_true.png)

**Analyse** : $HLC_{ext}$ est le mieux identifié (R² 0,73) : la météo extérieure, qui varie pendant l'essai, n'excite que ce chemin. Les trois constantes de temps sont identifiées au même niveau (R² ≈ 0,47), ce qui reflète leur forte corrélation physique ($\tau_\infty \approx 0{,}91\,\tau_b$). $HLC_{mit}$ reste quasiment non identifiable (R² 0,09) : rien dans l'essai ne sollicite séparément le chemin mitoyen. Les nuages s'aplatissent aux extrêmes : quand la mesure est ambiguë, le modèle se replie vers la valeur typique, ce qui est le comportement optimal en moyenne mais sous-estime les bâtiments très déperditifs.

### Courbe d'apprentissage

![Courbe d'apprentissage](docs/figures/results_learning_curve.png)

**Analyse** : la perte de validation (1,0 = prédicteur moyen) passe de 0,690 à 0,556 et reste sous la perte d'entraînement : **aucun sur-apprentissage**. Elle baisse encore à la 10e époque, donc un entraînement plus long améliorerait légèrement le score.

### Comparaison des modèles (test)

Comparaison sur les 200 000 simulations de test — MAPE (%), plus bas est meilleur :

| Modèle | HLC | HLC_ext | HLC_mit | τ_b | τ_n | τ_inf |
|---|---|---|---|---|---|---|
| Constante (médiane) | 17.188 | 29.594 | 22.259 | 19.191 | 17.256 | 19.595 |
| 1R1C | 16.931 | 28.416 | 22.001 | 19.206 | 17.430 | 19.579 |
| Ridge | 16.528 | 27.511 | 21.529 | 17.261 | 16.725 | 17.531 |
| Gradient Boosting | 16.192 | 26.200 | 21.426 | 16.317 | 16.145 | 16.539 |
| **ThermalNet** | **12.243** | **13.150** | **20.858** | **13.726** | **12.515** | **14.010** |

![Comparaison R²](docs/figures/results_comparison.png)

**Analyse** : ThermalNet divise par deux l'erreur sur $HLC_{ext}$ (26,2 % → 13,2 %) et multiplie le R² du HLC par 7 par rapport au meilleur modèle classique (0,06 → 0,43). L'écart vient de la lecture de la **courbe complète** : les descripteurs scalaires, même nombreux, ne la résument pas assez.

**Calibration de l'incertitude** : l'intervalle à 95 % prédit ($\pm 1{,}96\,\sigma$) contient la vraie valeur dans **95,5 % à 96,2 %** des cas selon l'indicateur, et l'erreur observée suit l'incertitude annoncée sur tous les déciles. Le σ prédit est donc un indicateur fiable de la confiance à accorder à chaque identification.

![Calibration](docs/figures/results_calibration.png)

### Ablations

Chaque ablation est entraînée sur 400 000 simulations avec **une seule modification** par rapport à la configuration de base (`configs/ablations/`). R² moyen par famille sur le test :

| Variante | HLC | Hb | CDT |
|---|---|---|---|
| Base (400 000 simulations) | 0.345 | 0.339 | 0.407 |
| Sans BiGRU | 0.337 | 0.334 | 0.404 |
| Sans les 17 descripteurs physiques | 0.346 | 0.340 | 0.404 |
| Capteur 0,01 °C | **0.457** | **0.423** | **0.480** |
| Capteur idéal (non arrondi) | **0.485** | **0.443** | **0.497** |
| Modèle final (1,6 M simulations) | 0.427 | 0.406 | 0.464 |

**Analyse** :

- La BiGRU et les descripteurs physiques n'apportent **presque rien** (< 0,01 de R²) : les convolutions dilatées extraient seules l'information qu'ils contiennent. Une version sans BiGRU (−28 % de paramètres) serait donc un choix équivalent.
- **Passer de 400 000 à 1,6 M simulations** fait gagner +0,08 de R² sur le HLC : le volume de données est un levier plus fort que l'architecture.
- **Le capteur est le levier dominant** : à 0,01 °C, le R² du HLC gagne +32 % et celui de $HLC_{ext}$ passe de 0,60 à 0,74. Au-delà de 0,01 °C, le gain devient faible.

## Étude d'identifiabilité

L'étude porte sur les 200 000 simulations de test et les 3 paramètres de sollicitation actifs. Comme le protocole est tiré indépendamment du bâtiment, les écarts d'erreur entre groupes s'interprètent comme des **effets du protocole**.

### 1. Sensibilité de chaque famille aux paramètres

Erreur relative de chaque famille par décile de chaque paramètre (1 = erreur moyenne de la famille), avec intervalle de confiance à 95 % (bootstrap) :

![Sensibilité](docs/figures/results_sensitivity.png)

| Paramètre | Effet sur HLC | Effet sur Hb | Effet sur CDT |
|---|---|---|---|
| Probabilité ON (0,4 → 1) | faible (12,7 % → 12,1 %) | **fort** : $HLC_{ext}$ 16,5 % → 11,2 % | **fort** : 14,7 % → 12,7 % |
| Durée des créneaux (0 → 2 h) | dégradé sous 0,4 h (+5 %) | dégradé sous 0,4 h : $HLC_{ext}$ 15,9 % vs 12,2 % | dégradé sous 0,4 h (+4 %) |
| Puissance (4 → 8 kW) | aucun | légère dégradation à forte puissance ($HLC_{ext}$ 12,7 % → 13,7 %) | aucun |

**Analyse** :

- **Ce qui favorise l'identification, c'est l'énergie injectée.** Une probabilité ON élevée allonge la chauffe et l'échauffement, ce qui sort davantage la courbe du bruit de quantification. Le seuil est net autour de 0,6–0,65. Les essais à chauffe continue (44 % du jeu) donnent la meilleure erreur sur $HLC_{ext}$ (11,2 % contre 14,7 % avec commutations) et sur τ_n.
- **Des créneaux trop courts (< 0,4 h) dégradent tout.** Le bâtiment, très inerte, filtre les commutations rapides : elles ajoutent peu d'information et réduisent l'échauffement net.
- **La puissance n'a pas d'effet sur le HLC ni sur les τ** dans la plage 4–8 kW. La légère dégradation de $HLC_{ext}$ à forte puissance est cohérente avec un signal météo (seule source d'information sur $HLC_{ext}$) qui devient relativement plus faible face à la chauffe ; c'est une hypothèse, pas un fait démontré.
- **$HLC_{mit}$ ne réagit à aucun paramètre** : aucune sollicitation de l'essai actuel ne le rend identifiable.

### 2. Importance des paramètres

Un gradient boosting apprend $\log(\text{erreur}) = f(\text{protocole})$ ; l'importance par permutation mesure la part d'erreur due à chaque paramètre.

![Importance](docs/figures/results_importance.png)

**Analyse** : la probabilité ON est le paramètre le plus influent, puis la durée des créneaux ; la puissance est négligeable. Mais le protocole n'explique au total que **moins de 4 % de la variance de l'erreur** par simulation (3,3 % pour $HLC_{ext}$, 0,1 % pour le HLC). L'essentiel de l'erreur vient de l'ambiguïté intrinsèque de la mesure — bâtiments indiscernables à 0,1 °C en 8 h, voir les jumeaux de l'EDA — et non du réglage de l'essai dans la plage explorée.

### 3. Compromis HLC ↔ constantes de temps

L'espace des protocoles est découpé en 64 cellules (quartiles de chaque paramètre, ≈ 3 100 simulations chacune) ; chaque cellule est un protocole type.

![Compromis](docs/figures/results_tradeoff.png)

| Protocole du front de Pareto | Puissance | Créneaux | Probabilité ON | MAPE HLC | MAPE Hb | MAPE CDT |
|---|---|---|---|---|---|---|
| Priorité HLC | 4,5 kW | 0,74 h | 0,63 | **11,2 %** | 15,7 % | 12,7 % |
| Priorité constantes de temps | 7,5 kW | 1,75 h | 0,77 | 11,7 % | 15,6 % | **12,3 %** |
| Pire cellule (référence) | 7,5 kW | 0,26 h | 0,48 | 14,7 % | 21,7 % | 16,4 % |

**Analyse** : le compromis HLC ↔ τ existe mais il est **faible** : passer d'un protocole à l'autre ne coûte que 0,5 point de MAPE, à peine plus que l'incertitude d'estimation d'une cellule (≈ 0,2 point). L'écart avec les pires protocoles est en revanche net (+3 points sur le HLC, +6 points sur Hb). La pire cellule combine créneaux très courts et probabilité ON faible. L'enjeu est donc surtout d'**éviter les mauvais protocoles**, plus que d'arbitrer entre familles.

### 4. Leviers hors protocole : capteur et durée de l'essai

![Durée](docs/figures/results_duration.png)

| Durée de l'essai | R² HLC | R² Hb | R² CDT |
|---|---|---|---|
| 2 h | 0.082 | 0.117 | 0.201 |
| 4 h | 0.231 | 0.264 | 0.324 |
| 6 h | 0.269 | 0.296 | 0.359 |
| 8 h | **0.345** | **0.339** | **0.407** |

**Analyse** : en 2 h, le HLC est presque non identifiable (R² 0,08) ; chaque heure supplémentaire améliore toutes les familles et la courbe ne sature pas encore à 8 h. Avec le capteur (tableau des ablations), la durée de l'essai pèse bien plus lourd que n'importe quel réglage de la sollicitation.

## Recommandations opérationnelles

Par ordre d'impact sur la qualité de l'identification :

1. **Utiliser un capteur de température à 0,01 °C.** C'est le levier le plus fort : +32 % de R² sur le HLC, $HLC_{ext}$ de 0,60 à 0,74, à durée et protocole égaux. Le surcoût matériel est faible face au gain.
2. **Ne pas raccourcir l'essai sous 8 h, et l'allonger si possible.** 4 h font perdre un tiers du R² du HLC, 2 h le rendent inexploitable. La précision augmente encore à 8 h.
3. **Injecter beaucoup d'énergie : probabilité ON ≥ 0,65**, une chauffe continue étant le choix le plus sûr. Sous 0,6, l'erreur sur Hb et les τ augmente de 10 à 20 %.
4. **Créneaux PRBS d'au moins 0,5 h.** Des commutations plus rapides sont filtrées par l'inertie du bâtiment.
5. **Puissance : libre entre 4 et 8 kW.** Sans effet mesurable sur le HLC et les τ, elle peut être choisie selon le confort, le coût ou l'équipement disponible.
6. **Selon l'indicateur prioritaire** : pour le HLC, ≈ 4,5 kW, créneaux de 0,75 h, probabilité ON ≈ 0,63 ; pour les constantes de temps, ≈ 7,5 kW, créneaux de 1,75 h, probabilité ON ≈ 0,77. L'écart étant faible, un protocole unique convient aux deux.
7. **Pour $HLC_{mit}$, changer d'essai plutôt que de réglage.** Aucun paramètre actuel ne le rend identifiable ; il faudrait solliciter le chemin mitoyen séparément, par exemple en pilotant ou en mesurant la zone voisine.
8. **Exploiter l'incertitude prédite.** Elle est bien calibrée : un σ élevé en fin d'essai peut déclencher sa prolongation ou un second essai.

## Limites & pistes d'amélioration

- **$HLC_{mit}$ non identifié** (R² 0,09) : c'est une limite du protocole, pas seulement du modèle, mais l'indicateur reste inexploitable en l'état.
- **Régression vers la moyenne** : les bâtiments extrêmes (HLC > 280 W/K, τ_b > 200 h) sont systématiquement sous-estimés. L'incertitude prédite le signale, mais le biais demeure.
- **Une seule graine par entraînement** : les écarts entre ablations inférieurs à 0,01 de R² ne sont pas significatifs.
- **Entraînement non convergé** : 10 époques ont suffi à dépasser nettement les baselines, mais la validation progressait encore.
- **Simulations uniquement**, avec une seule météo (2 mars, 8 h) et un seul type de bâtiment (RT2012, ITE lourd, 2 zones) : la transposition à d'autres météos, au bruit réel des capteurs et à l'occupation reste à valider.
- **Pistes** : entraîner plus longtemps et sur plusieurs graines, simplifier l'architecture (sans BiGRU), évaluer des essais plus longs que 8 h, et tester un protocole qui sollicite la zone mitoyenne.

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
├── artifacts/                  # Métriques, historiques, résumés, poids du modèle final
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

# 6. Générer les figures et tableaux de résultats
uv run python scripts/make_result_figures.py

# 7. Ouvrir le rapport
uv run jupyter lab notebooks/report.ipynb

# Tests et qualité du code
uv run pytest
uv run ruff check .
```

Les hyperparamètres (taux d'apprentissage, taille de batch, nombre d'époques, architecture, résolution du capteur, durée d'essai) se modifient dans les fichiers de `configs/`. Sans GPU local, le notebook `notebooks/kaggle_train.ipynb` exécute toute la chaîne sur un GPU Kaggle et produit `artifacts.zip`.
