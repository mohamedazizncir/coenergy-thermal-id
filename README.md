# Identification thermique d'un bâtiment par deep learning — assessment coEnergy

**Mohamed Aziz Ncir** · Assessment de stage PFE coEnergy · décembre 2026

À partir d'un essai de **8 heures** — la température intérieure mesurée $T_{int}(t)$ et la puissance de
chauffe injectée $U(t)$ — le modèle prédit les **6 indicateurs thermiques intrinsèques** d'un bâtiment,
puis l'étude d'identifiabilité établit **quels protocoles d'essai rendent ces indicateurs mesurables**.

| | |
|---|---|
| 📓 **Rapport exécutable** | [`notebooks/report.ipynb`](notebooks/report.ipynb) |
| 🧱 **Code** | paquet typé et documenté [`src/thermid/`](src/thermid) |
| ⚙️ **Reproduction** | `uv sync` puis 4 commandes (voir [Reproduire](#reproduire-les-résultats)) |
| 🧪 **Tests** | `uv run pytest` — 10 tests, sans données |

---

## En bref

> ⏳ *Section complétée avec les résultats finaux (entraînement Kaggle en cours).*

---

## 1. Le problème

| Famille | Indicateur | Unité | Ce qu'il mesure |
|---|---|---|---|
| **HLC** | $\mathrm{HLC}$ | W/K | pertes thermiques totales en régime permanent |
| **Hb** | $\mathrm{HLC}_{ext}$, $\mathrm{HLC}_{mit}$ | W/K | répartition des pertes : extérieur / espaces mitoyens |
| **CDT** | $\tau_b$, $\tau_n$, $\tau_\infty$ | h | inertie : décharge après saturation, persistance de la fraîcheur nocturne, temps de séjour moyen |

**Pourquoi c'est difficile.** Ces grandeurs décrivent le comportement du bâtiment sur des **dizaines à
centaines d'heures** (τ médians : 41 h à 138 h), alors que l'essai n'en dure que **8**, avec un capteur
arrondi à **0,1 °C**. On n'observe que le tout début d'une réponse qui n'atteint jamais son régime
permanent : c'est un **problème inverse mal posé**. L'EDA le démontre par l'exemple :

<p align="center"><img src="docs/figures/eda_twins.png" width="900"></p>

*Deux bâtiments dont le HLC diffère d'un tiers (261 vs 172 W/K) et τb de 50 % produisent **exactement la
même mesure** pendant 8 h (écart brut ≤ 0,004 °C). Aucun algorithme ne peut les distinguer : une partie
de l'erreur est fixée par le protocole et le capteur, pas par le modèle.*

---

## 2. Pipeline

```mermaid
flowchart LR
    A["Drive coEnergy<br/>40 × batch_*.pt<br/>2 M simulations"] -->|build_cache| B["Cache NumPy<br/>memory-mapped<br/>T, U : N×240 · y : N×6"]
    B --> C["Découpage par fichier<br/>train 1,6 M · val 200 k · test 200 k"]
    C --> D["Modèle de capteur<br/>arrondi 0,1 °C"]
    D --> E["Canaux physiques<br/>ΔT · U · E(t) · ΔT/E"]
    D --> F["17 descripteurs<br/>fit 1R1C, énergie…"]
    E --> G["ThermalNet"]
    F --> G
    F --> H["Baselines<br/>1R1C · Ridge · GBM"]
    G --> I["Métriques par famille<br/>+ incertitude"]
    H --> I
    I --> J["Identifiabilité<br/>sensibilité · importance · Pareto"]
    J --> K["Recommandations<br/>de protocole"]
```

| Étape | Choix | Pourquoi |
|---|---|---|
| **Cache** | pickles → `.npy` memory-mappés, une seule fois (≈ 1 min) | chargement instantané, sous-échantillonnage sans tout charger en RAM |
| **Capteur** | température brute dans le cache ; arrondi 0,1 °C de l'énoncé appliqué à la volée | permet de **mesurer le coût du capteur** (ablation) |
| **Découpage** | par fichier : 1–32 train, 33–36 val, 37–40 test | aucune fuite ; le test n'est utilisé qu'une fois |
| **Entrées** | $\Delta T$, $U$, énergie cumulée $E(t)$, gain apparent $\Delta T/E$ | le bilan d'énergie est au cœur de la physique |

---

## 3. Analyse exploratoire : ce que disent les données

| # | Constat | Conséquence pour la modélisation |
|---|---|---|
| 1 | Sur 12 paramètres de sollicitation, **seuls 3 varient** : puissance (4–8 kW), durée des créneaux PRBS (0–2 h), rapport cyclique (0,4–1) | l'étude d'identifiabilité porte sur ces 3 « boutons » |
| 2 | Le protocole est tiré **indépendamment** du bâtiment (\|ρ\| < 0,01) | expérience randomisée → l'effet du protocole sur l'erreur est **causal** |
| 3 | $\mathrm{HLC}=\mathrm{HLC}_{ext}+\mathrm{HLC}_{mit}$ et $\tau_n<\tau_\infty<\tau_b$ dans **100 %** des cas | contraintes **garanties par construction** dans la tête du réseau |
| 4 | Capacité $C=\tau_b\cdot\mathrm{HLC}\approx 30$ kWh/K quasi constante → $\tau_b\approx C/\mathrm{HLC}$ | familles fortement liées → **un seul réseau multi-sorties** |
| 5 | $\mathrm{HLC}_{ext}$ et $\mathrm{HLC}_{mit}$ décorrélés (ρ = 0,00) | la répartition est une information nouvelle, et la plus difficile |
| 6 | Cibles positives, asymétriques, sur des échelles différentes | perte en **log** (erreur relative), standardisée par indicateur |
| 7 | Échauffement médian ~2,6 °C : à 0,1 °C, **une courbe = ~25 valeurs distinctes** | le capteur détruit l'information fine → étude de résolution |
| 8 | ~40 % des essais sont un **échelon de chauffe pur** (aucune commutation) | question : un échelon est-il moins informatif qu'un PRBS ? |

<p align="center"><img src="docs/figures/eda_examples.png" width="900"></p>
<p align="center"><img src="docs/figures/eda_target_corr.png" width="430"> <img src="docs/figures/eda_independence.png" width="430"></p>

---

## 4. Modèle : ThermalNet

```mermaid
flowchart LR
    X["4 canaux × 240 pas"] --> S["Conv1d k=5"]
    S --> R["6 blocs résiduels dilatés<br/>d = 1,2,4,…,32<br/>champ réceptif 253 pas"]
    R --> G["BiGRU<br/>(séquence ×½)"]
    G --> P["pooling<br/>moyenne · max · dernier · attention"]
    Z["17 descripteurs physiques"] --> M
    P --> M["MLP"]
    M --> H["Tête physique"]
    M --> V["Tête d'incertitude<br/>σ par indicateur"]
    H --> Y["HLC · HLC_ext · HLC_mit<br/>τb · τn · τ∞"]
```

**Tête physique** — 5 sorties libres $q$ transformées en 6 indicateurs cohérents pour *n'importe quels*
poids :

$$\mathrm{HLC}=e^{q_0}\quad \mathrm{HLC}_{ext}=\sigma(q_1)\,\mathrm{HLC}\quad \mathrm{HLC}_{mit}=\mathrm{HLC}-\mathrm{HLC}_{ext}\quad \tau_n=e^{q_2}\quad \tau_\infty=\tau_n+e^{q_3}\quad \tau_b=\tau_\infty+e^{q_4}$$

**Perte** — erreur quadratique en log, standardisée par indicateur, chaque **famille** pesant 1/3 ;
la tête d'incertitude est apprise par vraisemblance gaussienne sur les résidus *détachés* (elle prédit sa
propre erreur sans dégrader la précision).

**Baselines** — constante, identification physique **1R1C** (moindres carrés vectorisés), ridge et
gradient boosting sur 17 descripteurs physiques.

---

## 5. Résultats

> ⏳ *Complété avec les résultats du test (200 000 simulations jamais vues).*

---

## 6. Identifiabilité : quel protocole pour quel indicateur ?

> ⏳ *Complété avec les résultats.*

Premier résultat, sur la baseline gradient boosting : **la résolution du capteur est un levier de
premier ordre**.

| R² (gradient boosting, mêmes descripteurs) | HLC | HLC_ext | HLC_mit | τb | τn | τ∞ |
|---|---|---|---|---|---|---|
| capteur **0,1 °C** (énoncé) | 0,06 | 0,09 | 0,03 | 0,25 | 0,12 | 0,26 |
| capteur **0,01 °C** | 0,22 | 0,38 | 0,04 | 0,32 | 0,28 | 0,32 |
| capteur idéal | 0,21 | 0,39 | 0,05 | 0,31 | 0,29 | 0,31 |

---

## 7. Recommandations opérationnelles

> ⏳ *Complété avec les résultats.*

---

## Structure du dépôt

```
├── src/thermid/              paquet Python (typé, documenté)
│   ├── util_assessement.py   chargeur fourni par coEnergy (inchangé)
│   ├── data.py               cache NumPy, chargement memory-mapped, découpage par fichier
│   ├── features.py           modèle de capteur, canaux d'entrée, descripteurs physiques, fit 1R1C
│   ├── eda.py                fonctions d'analyse exploratoire
│   ├── models.py             ThermalNet, tête physique
│   ├── metrics.py            perte log-standardisée, métriques par indicateur et par famille
│   ├── train.py              configuration, entraînement (AMP, OneCycle), inférence, checkpoints
│   ├── baselines.py          constante, 1R1C, ridge, gradient boosting
│   ├── identifiability.py    sensibilité, importance, cellules de protocole, front de Pareto
│   └── plots.py              figures (palette unique, validée daltonisme)
├── scripts/                  points d'entrée en ligne de commande
├── configs/                  final.yaml + ablations/ (une modification à la fois)
├── notebooks/
│   ├── report.ipynb          rapport exécutable (livrable principal)
│   └── kaggle_train.ipynb    exécution GPU sur Kaggle
├── tests/                    tests unitaires (contraintes physiques, fit 1R1C, découpage, métriques)
├── docs/figures/             figures du README
└── artifacts/                métriques, historiques, poids du modèle final
```

---

## Reproduire les résultats

```bash
uv sync                                          # environnement exact (uv.lock), PyTorch CUDA 12.6
uv run python scripts/download_data.py           # 40 batchs depuis le Drive coEnergy (≈ 4 Go)
uv run python scripts/build_cache.py             # cache NumPy (≈ 1 min)
uv run python scripts/train.py --config configs/final.yaml
uv run python scripts/run_baselines.py
uv run python scripts/identifiability.py --run artifacts/runs/final
uv run jupyter lab notebooks/report.ipynb
```

Sans GPU local : [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) exécute toute la chaîne sur
un GPU Kaggle (T4) et produit `artifacts.zip`.

Qualité : `uv run pytest` · `uv run ruff check .`
