# coEnergy Assessment — compte rendu

- [Le problème](#le-problème)
- [Comment j'ai travaillé](#comment-jai-travaillé)
- [La démarche](#la-démarche)
- [Ce que montrent les données](#ce-que-montrent-les-données)
- [Méthodologie & Traitement des données](#méthodologie--traitement-des-données)
- [Modèle & Contrainte physique](#modèle--contrainte-physique)
- [Résultats](#résultats)
  - [Analyse critique des erreurs](#analyse-critique-des-erreurs)
  - [Version 1 contre version finale](#version-1-complexe-contre-version-finale-simple)
- [Pourquoi HLC_mit n'est pas identifiable](#pourquoi-hlc_mit-nest-pas-identifiable)
- [Quel essai choisir ?](#quel-essai-choisir-)
- [Recommandations](#recommandations)
- [Limites](#limites)
- [Structure du projet](#structure-du-projet)
- [Comment exécuter le code](#comment-exécuter-le-code)

## Le problème

On chauffe un logement pendant **8 h** et on mesure deux courbes, toutes les 2 min : la température intérieure $T_{int}(t)$ et la puissance de chauffe $U(t)$. À partir de ces deux courbes, il faut retrouver 6 chiffres qui décrivent le bâtiment :

| Famille | Indicateur | Ce qu'il dit du bâtiment |
|---|---|---|
| **HLC** | HLC (W/K) | combien de chaleur il perd au total |
| **Hb** | $HLC_{ext}$, $HLC_{mit}$ (W/K) | par où : vers l'extérieur ou vers le logement voisin |
| **CDT** | $\tau_b$, $\tau_n$, $\tau_\infty$ (h) | son inertie : en combien de temps il se refroidit |

Puis déterminer **quels réglages de l'essai** permettent de bien mesurer chaque indicateur.

## Comment j'ai travaillé

Plutôt que de partir d'une page blanche, j'ai d'abord regardé ce qui existait, puis je suis parti du meilleur de chaque travail pour l'adapter à mes données et le simplifier.

**1. Chercher.** J'ai lu l'énoncé et l'article de coEnergy, puis cherché sur GitHub (« Assessment coEnergy », « coenergy ») des travaux sur le même sujet. J'en ai retenu 7, dont j'ai lu le README, les résultats et, pour plusieurs, le code.

**2. Extraire le positif et le négatif de chacun.**

| Dépôt | Ce que j'ai gardé | Ce que j'ai évité |
|---|---|---|
| [hpavy/assessment_coenergy](https://github.com/hpavy/assessment_coenergy) | le README le plus clair : un plan simple (méthodologie → modèle → baselines → résultats → exécution) ; un CNN dilaté | pas d'étude de l'influence des réglages de l'essai (2ᵉ mission) |
| [Fareshd049/coenergy-assessment](https://github.com/Fareshd049/coenergy-assessment) | des figures soignées dans le README ; un notebook comme rapport | un rapport long, avec beaucoup de variantes : difficile à suivre |
| [soufiane-ech/coEnergy-assessment](https://github.com/soufiane-ech/coEnergy-assessment), [BigB021/coenergy-assessment](https://github.com/BigB021/coenergy-assessment) | la **tête physique** qui garantit les contraintes par construction ; une baseline constante ; l'erreur selon les réglages (créneaux longs = mieux) | CNN-GRU, moyenne de 3 modèles, modèles 4 à 5 fois plus gros… pour presque le même score, de leur propre aveu |
| [jihanejra/Deep-Learning-…](https://github.com/jihanejra/Deep-Learning-pour-la-caracterisation-energetique-des-batiments) | l'encodage des cibles qui impose $\tau_n < \tau_\infty < \tau_b$ | un Transformer testé et 5 canaux d'entrée, pour un gain de 1 % au plus |
| [elmehdisahhar/thermal-id](https://github.com/elmehdisahhar/thermal-id) | un CNN résiduel simple ; un découpage par fichier ; l'effet de l'arrondi du capteur | — |
| [bilal-aouiss/coenergy](https://github.com/bilal-aouiss/coenergy) | la comparaison de plusieurs architectures | aucun chiffre de résultat dans le README |

**3. Vérifier que c'est applicable.** Premier constat important : **mes données ne sont pas les leurs.** Ils ont 480 pas à 1 min, une température de départ de 24,6 °C et un chauffage de 0 ou 7 kW. J'ai 240 pas à 2 min, 4,3 °C au départ, de 4 à 8 kW, et un bâtiment lourd dont les constantes de temps sont 3 fois plus longues. Leurs résultats ne sont donc **ni comparables ni réutilisables** : j'ai refait toute l'exploration des données de zéro.

**4. Construire, mesurer, simplifier.** Ma première version (V1) cumulait les idées : CNN + GRU, 4 courbes d'entrée (dont l'énergie cumulée), 17 indices physiques et une incertitude prédite. En retirant un élément à la fois, j'ai vu que le GRU et les 17 indices apportaient chacun **moins de 0,01 de R²**. J'ai donc écrit une version simple (V2) : un CNN qui lit seulement $T$ et $U$, avec la tête physique. Elle a 2 fois moins de paramètres et elle est beaucoup plus facile à expliquer, au prix d'un peu de précision. La comparaison chiffrée est dans [Version 1 contre version finale](#version-1-complexe-contre-version-finale-simple). Le code de la V1 reste consultable dans l'historique du dépôt (commit `bc06afc`).

**Usage de l'IA.** J'ai travaillé avec un assistant IA (Claude Code). Il m'a servi à lire et résumer les dépôts, écrire et tester le code, et lancer les analyses. Les décisions sont les miennes : quelles sources suivre, le critère « simple et explicable avant tout », abandonner la version complexe, et vérifier chaque résultat avant de l'écrire. Les entraînements ont tourné sur un GPU Kaggle.

## La démarche

```mermaid
flowchart LR
    A["1. Explorer<br/>les données"] --> B["2. Préparer<br/>capteur 0,1 °C · découpage"]
    B --> C["3. Modéliser<br/>CNN + tête physique"]
    C --> D["4. Évaluer<br/>vs 2 baselines"]
    D --> E["5. Analyser<br/>quel essai, quelle durée,<br/>quel capteur ?"]
```

Chaque choix de modélisation découle d'un constat fait sur les données : la section suivante les présente, avec la décision qui en découle.

## Ce que montrent les données

Le jeu fourni contient **2 000 000 de simulations** d'un même type de bâtiment (RT2012, isolation par l'extérieur, structure lourde, 2 zones), en 40 fichiers de 50 000.

![Exemples d'essais](docs/figures/eda_examples.png)

**1. L'essai n'a que 3 vrais réglages.** Sur les 12 paramètres de sollicitation, 8 sont constants et un neuvième est le double d'un autre. Restent : la **puissance** (4 à 8 kW), la **durée des créneaux** ON/OFF (0 à 2 h) et la **probabilité d'être allumé** (0,4 à 1). Ils sont tirés au hasard, **indépendamment du bâtiment** : on peut donc mesurer leur effet comme dans une expérience contrôlée.

**2. Les indicateurs obéissent à des règles exactes.** $HLC = HLC_{ext} + HLC_{mit}$ et $\tau_n < \tau_\infty < \tau_b$ sont vrais dans 100 % des simulations. → *Décision : le modèle doit les respecter par construction.*

![Indicateurs](docs/figures/eda_targets.png)

**3. Le bâtiment réagit lentement et le capteur est grossier.** Les constantes de temps (40 à 140 h) dépassent de loin la durée de l'essai (8 h), et la température ne monte que de 2,6 °C en moyenne. Arrondie à 0,1 °C, une courbe ne prend qu'environ 25 valeurs différentes. → *Décision : mesurer ce que coûtent la durée et le capteur.*

**4. Certains bâtiments sont indiscernables.** Deux bâtiments à 261 et 172 W/K donnent **exactement la même mesure** pendant 8 h :

![Jumeaux](docs/figures/eda_twins.png)

Aucun modèle ne peut les distinguer : une partie de l'erreur est due à l'essai, pas au modèle. → *Décision : étudier comment l'essai influence l'erreur.*

## Méthodologie & Traitement des données

Le découpage se fait **par fichier**, pour qu'aucune simulation ne soit partagée :

- **80 %** pour l'entraînement (`train`, fichiers 1 à 32, 1,6 M simulations)
- **10 %** pour la validation (`val`, fichiers 33 à 36) : on garde l'époque où le modèle est le meilleur sur ces données
- **10 %** pour le test (`test`, fichiers 37 à 40, 200 000 simulations) : utilisé une seule fois, à la fin

**Capteur** : comme l'impose l'énoncé, la température est arrondie à 0,1 °C avant d'être donnée aux modèles.

**Erreur relative** : les indicateurs ont des unités et des ordres de grandeur différents (W/K, heures). Le modèle apprend donc sur leur logarithme, standardisé :

$$z_k = \frac{\log y_k - \mu_k}{\sigma_k}$$

Une erreur en log est une erreur en **pourcentage** : les 6 indicateurs comptent autant dans l'apprentissage.

> **Note importante** : $\mu_k$, $\sigma_k$ et la normalisation des courbes sont calculés **uniquement sur le train**, puis appliqués tels quels à la validation et au test.

## Modèle & Contrainte physique

```mermaid
flowchart LR
    X["T(t), U(t)<br/>240 pas"] --> C["CNN 1D<br/>6 blocs"]
    C --> P["moyenne · max ·<br/>valeur finale"]
    P --> M["MLP"]
    M --> H["Tête physique"]
    H --> Y["HLC · HLC_ext · HLC_mit<br/>τb · τn · τ∞"]
```

Choix d'architecture :

- **Un CNN 1D** lit les deux courbes. Ses filtres « regardent » la courbe à 6 échelles de plus en plus larges (de 2 min à 8 h), pour voir à la fois les commutations du chauffage et la tendance lente.
- **Résumé de la courbe** : la moyenne, le maximum et la valeur finale de ce que le CNN a extrait.
- **Un seul modèle pour les 6 indicateurs** : ils sont fortement liés (un bâtiment qui perd beaucoup se refroidit vite), le modèle partage donc ce qu'il apprend entre eux.

**Contrainte physique majeure** : le réseau ne sort pas directement les 6 indicateurs mais 5 nombres libres $q$, que la **tête physique** transforme :

- **Hb** : $HLC = e^{q_0}$, $HLC_{ext} = \text{sigmoïde}(q_1) \cdot HLC$, $HLC_{mit} = HLC - HLC_{ext}$
- **CDT** : $\tau_n = e^{q_2}$, $\tau_\infty = \tau_n + e^{q_3}$, $\tau_b = \tau_\infty + e^{q_4}$

Ainsi $HLC = HLC_{ext} + HLC_{mit}$, les valeurs positives et l'ordre $\tau_n < \tau_\infty < \tau_b$ sont **toujours** respectés, quels que soient les poids du réseau.

## Résultats

Trois modèles, évalués sur les **200 000 simulations de test** :

| Modèle | Idée |
|---|---|
| **Médiane** | répond toujours le bâtiment typique : le score à battre |
| **Gradient boosting** | méthode classique, sur 8 indices calculés à la main (échauffement final, énergie injectée…) |
| **CNN** | lit les courbes complètes |

Trois métriques, chacune répond à une question :

- **MAE** : de combien se trompe-t-on, en W/K ou en heures ?
- **Erreur (%)** : de combien en pourcentage ?
- **R²** : quelle part des différences entre bâtiments le modèle explique-t-il ? (0 = pas mieux que la médiane, 1 = parfait)

**Erreur moyenne (%)** — plus bas est meilleur, le meilleur en gras :

| Modèle | HLC | HLC<sub>ext</sub> | HLC<sub>mit</sub> | τ<sub>b</sub> | τ<sub>n</sub> | τ<sub>∞</sub> |
|---|---:|---:|---:|---:|---:|---:|
| Médiane | 17.2 % | 29.6 % | 22.3 % | 19.2 % | 17.3 % | 19.6 % |
| Gradient boosting | 16.5 % | 27.0 % | 21.5 % | 17.0 % | 16.5 % | 17.3 % |
| CNN | **12.4 %** | **13.6 %** | **21.1 %** | **14.1 %** | **13.0 %** | **14.4 %** |

**MAE** (W/K pour HLC, heures pour τ) :

| Modèle | HLC | HLC<sub>ext</sub> | HLC<sub>mit</sub> | τ<sub>b</sub> | τ<sub>n</sub> | τ<sub>∞</sub> |
|---|---:|---:|---:|---:|---:|---:|
| Médiane | 35.2 | 28.6 | 22.3 | 27.6 | 7.4 | 25.4 |
| Gradient boosting | 34.3 | 27.4 | 21.8 | 24.4 | 7.0 | 22.4 |
| CNN | **26.6** | **14.5** | **21.1** | **20.0** | **5.4** | **18.5** |

**R²** — plus haut est meilleur :

| Modèle | HLC | HLC<sub>ext</sub> | HLC<sub>mit</sub> | τ<sub>b</sub> | τ<sub>n</sub> | τ<sub>∞</sub> |
|---|---:|---:|---:|---:|---:|---:|
| Médiane | 0.00 | 0.00 | -0.01 | -0.03 | -0.03 | -0.03 |
| Gradient boosting | 0.04 | 0.05 | 0.03 | 0.20 | 0.10 | 0.21 |
| CNN | **0.40** | **0.68** | **0.09** | **0.46** | **0.45** | **0.46** |

**Par famille** (moyenne des indicateurs de la famille) :

| Famille | Erreur (%) | R² |
|---|---:|---:|
| HLC | 12.4 % | 0.40 |
| Hb | 17.4 % | 0.39 |
| CDT | 13.8 % | 0.46 |

**Contraintes physiques** : 0 % de violation sur le test ($HLC = HLC_{ext} + HLC_{mit}$, valeurs positives, $\tau_n < \tau_\infty < \tau_b$), par construction.

![Comparaison des modèles](docs/figures/results_comparison.png)

![Prédit contre vrai](docs/figures/results_pred_vs_true.png)

![Courbe d'apprentissage](docs/figures/results_learning_curve.png)

Ce qu'il faut retenir :

- **Le CNN est le meilleur sur les 6 indicateurs.** Le plus grand gain est sur $HLC_{ext}$ : l'erreur passe de 30 % (médiane) à 14 %, et le R² atteint 0,68.
- **Le gradient boosting fait à peine mieux que la médiane.** 8 indices résumés ne suffisent pas : l'information utile est dans la **forme** de la courbe, que le CNN lit en entier.
- **Les R² restent modérés** (0,4 à 0,7, hors $HLC_{mit}$). C'est cohérent avec le constat 4 : des bâtiments différents donnent la même mesure, une partie de l'erreur vient donc de l'essai lui-même.
- **Les prédictions sont resserrées vers le centre** : les bâtiments extrêmes (très isolés ou très déperditifs) sont ramenés vers la moyenne (détail ci-dessous).
- **Pas de sur-apprentissage** : à la fin, l'erreur de validation rejoint celle d'entraînement. La bosse des époques 3 à 5 correspond au moment où le *learning rate* est le plus élevé ; elle disparaît quand il redescend. Un premier entraînement, avec arrêt anticipé, s'était arrêté sur cette bosse (R² du HLC 0,27) : je l'ai relancé sans arrêt anticipé.
- **$HLC_{mit}$ n'est pas mieux prédit que par la médiane**, par aucun modèle. La section suivante explique pourquoi.

### Analyse critique des erreurs

**Incertitude des scores.** Les intervalles de confiance à 95 % (bootstrap, 200 tirages sur les 200 000 simulations de test) sont très étroits : R² du HLC entre 0,396 et 0,402, erreur entre 12,35 % et 12,43 %. Les écarts avec les baselines sont donc largement significatifs. Ces intervalles ne mesurent pas la variabilité d'un entraînement à l'autre (une seule graine).

**Erreur selon le bâtiment.** On range les bâtiments en 5 groupes égaux selon la vraie valeur de chaque indicateur :

![Biais selon le bâtiment](docs/figures/results_bias.png)

- **Au centre, le modèle est précis** : environ 9 % d'erreur sur le HLC pour les bâtiments « moyens ».
- **Aux extrêmes, il ramène vers la moyenne** : le cinquième des bâtiments au HLC le plus faible est surestimé de 19 % en moyenne, le cinquième le plus élevé est sous-estimé de 16 %. Même chose pour les τ (+21 % / −16 %).
- **$HLC_{mit}$ est l'extrême de ce comportement** (+44 % / −26 %) : le modèle répond presque la même valeur pour tous les bâtiments, faute d'information (voir plus bas).

C'est le comportement attendu quand la mesure ne suffit pas à trancher : face à des bâtiments indiscernables (constat 4), la réponse la plus sûre est une valeur prudente. Pour un usage réel, il faut donc se méfier des bâtiments annoncés comme très performants ou très déperditifs.

### Version 1 (complexe) contre version finale (simple)

Avant le modèle final, j'ai construit une version plus riche (V1) en combinant les meilleures idées des travaux étudiés. Elle a été évaluée dans les mêmes conditions : même découpage, même capteur 0,1 °C, même test.

**L'approche de la V1 :**

- **ThermalNet** : CNN dilaté (6 blocs résiduels), puis une **BiGRU** sur la séquence sous-échantillonnée et un **pooling par attention** ;
- **4 courbes d'entrée** : $T - T_0$, $U$, l'énergie cumulée $E(t) = \int_0^t U\,dt$ et le gain apparent $\Delta T / E$ ;
- **17 indices physiques** ajoutés à la tête : échauffements, pente finale, saut initial, énergie, statistiques de puissance, commutations, et les paramètres d'un **modèle 1R1C** ajusté sur chaque courbe ($H$, $C$, $\tau = C/H$…) ;
- **une incertitude prédite** par indicateur (perte gaussienne), pour donner un intervalle de confiance ;
- la même tête physique, et 4 baselines : constante, 1R1C, Ridge et gradient boosting sur les 17 indices.

**Ses résultats** (1,6 M simulations, 10 époques, 0 % de violation physique) :

| R² sur le test | HLC | HLC<sub>ext</sub> | HLC<sub>mit</sub> | τ<sub>b</sub> | τ<sub>n</sub> | τ<sub>∞</sub> |
|---|---:|---:|---:|---:|---:|---:|
| Constante | 0.00 | 0.00 | -0.01 | -0.03 | -0.03 | -0.03 |
| 1R1C | -0.01 | -0.02 | -0.01 | 0.01 | 0.00 | 0.01 |
| Ridge (17 indices) | 0.03 | 0.02 | 0.03 | 0.18 | 0.07 | 0.18 |
| Gradient boosting (17 indices) | 0.06 | 0.10 | 0.04 | 0.26 | 0.13 | 0.27 |
| **ThermalNet (V1)** | **0.43** | **0.72** | **0.09** | **0.47** | **0.46** | **0.47** |
| *Erreur ThermalNet (%)* | *12.2* | *13.2* | *20.9* | *13.7* | *12.5* | *14.0* |
| *Couverture de l'intervalle à 95 %* | *95.7 %* | *96.0 %* | *96.2 %* | *95.5 %* | *95.6 %* | *95.6 %* |

- Le **1R1C** (un mur, une capacité) ne prédit rien : un modèle physique trop simple ne suffit pas sur 8 h pour un bâtiment lourd.
- L'**incertitude** était bien calibrée : les intervalles à 95 % contenaient la vraie valeur dans 95,5 à 96,2 % des cas.
- Les **ablations** (400 000 simulations) donnaient déjà les mêmes leçons que la V2. Capteur 0,01 °C : R² du HLC de 0,35 à 0,46, et 0,49 avec un capteur parfait. Essai de 2 h : R² du HLC de 0,08.
- L'**étude des protocoles** menait aux mêmes conclusions : la probabilité d'être allumé est le levier principal (erreur sur $HLC_{ext}$ de 16,5 % à 11,2 %), les créneaux très courts dégradent l'estimation, la puissance compte peu, et rien ne change $HLC_{mit}$. Le protocole explique toutefois moins de 4 % de la variance de l'erreur d'une simulation à l'autre.

**Pourquoi j'ai simplifié.** Les ablations ont montré que le GRU et les 17 indices (dont le 1R1C) n'apportaient rien. La V1 était difficile à expliquer pour un gain que les mesures ne retrouvaient pas. Les tableaux suivants comparent les deux versions.

Même entraînement (400 000 simulations, 8 époques), même test (200 000 simulations). Chaque colonne de la V1 retire un seul élément :

| R² sur le test | V1 complète | V1 sans GRU | V1 sans les 17 indices | V2 + énergie | **V2 (finale)** |
|---|---:|---:|---:|---:|---:|
| HLC | **0.345** | 0.337 | 0.346 | 0.330 | 0.297 |
| HLC<sub>ext</sub> | **0.599** | 0.586 | **0.599** | 0.578 | 0.545 |
| τ<sub>b</sub> | **0.411** | 0.408 | 0.409 | 0.403 | 0.397 |
| τ<sub>n</sub> | **0.396** | 0.393 | 0.391 | 0.382 | 0.372 |
| Erreur HLC (%) | **13.2** | 13.2 | 13.2 | 13.4 | 13.5 |

| Complexité | V1 | V2 |
|---|---|---|
| Entrées | 4 courbes + 17 indices calculés | 2 courbes ($T$, $U$) |
| Paramètres | 414 000 | 192 000 |
| Code (`src/`) | ≈ 1 950 lignes | ≈ 1 300 lignes |

Ce qu'on en tire :

- **Le GRU et les 17 indices sont inutiles** : les retirer change le R² de moins de 0,01.
- **La V1 reste meilleure d'environ 0,05 de R² sur le HLC à 400 000 simulations**, surtout grâce à l'**énergie cumulée** $\int U\,dt$ donnée en entrée. L'ajouter à la V2 récupère les deux tiers de l'écart (0,30 → 0,33). Le reste vient des autres choix de la V1 (canal $\Delta T / E$, réseau plus large), que je n'ai pas mesurés séparément.
- **Mon choix** : la V2. Elle est plus petite, se comprend en une phrase (« un CNN lit les deux courbes de l'énoncé ») et chaque élément y a une raison d'être. Ajouter l'énergie cumulée est la première amélioration à faire (voir [Limites](#limites)).

**Sur les 1,6 M simulations**, l'écart se réduit encore :

| R² sur le test | HLC | HLC<sub>ext</sub> | HLC<sub>mit</sub> | τ<sub>b</sub> | τ<sub>n</sub> | τ<sub>∞</sub> |
|---|---:|---:|---:|---:|---:|---:|
| V1 (10 époques) | 0.43 | 0.72 | 0.09 | 0.47 | 0.46 | 0.47 |
| **V2 (12 époques)** | 0.40 | 0.68 | 0.09 | 0.46 | 0.45 | 0.46 |

Avec 2 fois moins de paramètres, la V2 est à 0,03 de la V1 sur le HLC et à 0,01 sur les τ.

## Pourquoi HLC_mit n'est pas identifiable

Un logement perd sa chaleur par deux chemins : **vers l'extérieur** ($HLC_{ext}$) et **vers le logement voisin** ($HLC_{mit}$). La mesure ne montre que le total.

- Pour savoir quelle part passe par chaque chemin, il faut un signal qui agit **sur un seul des deux**.
- **Côté extérieur, ce signal existe** : la température extérieure change pendant l'essai (météo du 2 mars, à partir de 8 h ; près de la moitié des courbes descendent sous la température de départ). Ces variations ne passent que par le chemin extérieur, ce qui explique que $HLC_{ext}$ soit mesurable.
- **Côté voisin, aucun signal équivalent** : rien dans les données ne distingue ce chemin, et aucun réglage de l'essai ne change l'erreur sur $HLC_{mit}$. Le modèle ne peut donc l'obtenir que par soustraction : $HLC_{mit} = HLC - HLC_{ext}$.
- Toute l'erreur sur le HLC retombe alors sur $HLC_{mit}$. Elle est du même ordre que l'écart naturel entre bâtiments, d'où un score proche de celui de la médiane.

C'est une limite de l'**essai**, pas du modèle : pour mesurer $HLC_{mit}$, il faudrait aussi faire varier ou mesurer la température du logement voisin.

## Quel essai choisir ?

Trois questions, une figure chacune :

1. **Quels réglages de l'essai ?** Erreur du modèle final selon la puissance, la durée des créneaux et la probabilité d'être allumé. Grâce au tirage au hasard, un écart d'erreur s'explique par le réglage lui-même.
2. **Quelle durée d'essai ?** Le même modèle entraîné sur 2, 4, 6 et 8 h.
3. **Quel capteur ?** Le même modèle avec un capteur à 0,1 °C et à 0,01 °C.

Chaque étude ne change **qu'une seule chose** par rapport à une référence commune (`configs/studies/`, 400 000 simulations).

### 1. Quels réglages de l'essai ?

Les 200 000 essais de test sont rangés en 5 groupes égaux selon chaque réglage. Pour chaque groupe, on calcule l'erreur moyenne du modèle final (intervalle de confiance à 95 % : environ ± 0,1 point, trop fin pour être visible).

![Réglages de l'essai](docs/figures/results_settings.png)

| Réglage | Effet sur l'erreur | Indicateurs concernés |
|---|---|---|
| **Probabilité d'être allumé** | le levier principal : de 0,46 à 0,94, l'erreur sur $HLC_{ext}$ passe de 17 % à 12 %, celle sur $\tau_b$ de 16 % à 13 %. Le gain s'arrête vers 0,7 | HLC, $HLC_{ext}$, CDT |
| **Durée des créneaux** | 2ᵉ levier : les créneaux très courts (moins de 0,4 h) dégradent l'erreur sur $HLC_{ext}$ (17 % contre 13 %) et sur $\tau_n$ (14 % contre 13 %). Au-delà de 0,4 h, presque plus d'effet | HLC, $HLC_{ext}$, $\tau_n$ |
| **Puissance** | sans effet sur le HLC et les τ (moins de 0,1 point) ; $HLC_{ext}$ est un peu meilleur à faible puissance (13 % contre 14 %) | $HLC_{ext}$, faiblement |
| *(tous)* | l'erreur sur $HLC_{mit}$ reste à 21 % quel que soit le réglage | $HLC_{mit}$ |

Explication simple : un chauffage **souvent allumé, sans commutations trop rapides**, fait monter la température plus haut et plus régulièrement. Le signal dépasse alors nettement la précision du capteur (0,1 °C), et la réponse du bâtiment devient lisible.

**Réglages combinés.** Les deux réglages qui comptent sont croisés (4 × 4 groupes, environ 12 500 essais par case) :

![Carte des réglages](docs/figures/results_map.png)

- **Le pire cas est le même pour les deux familles** : un chauffage rarement allumé (p ≈ 0,5) avec des créneaux courts (0,25 h), soit 14,7 % d'erreur sur le HLC et 16,5 % sur les τ.
- **À probabilité faible, des créneaux longs compensent** en grande partie (HLC 11,8 % avec des créneaux de 1,75 h). À probabilité élevée, la durée des créneaux ne compte presque plus.

**Compromis HLC ↔ τ : faible, mais réel.** Le HLC est le mieux estimé à probabilité moyenne (p ≈ 0,63, créneaux de 0,75 h : 11,6 %). Les τ préfèrent un chauffage plus souvent allumé (p ≈ 0,78, créneaux de 1,75 h : 12,8 %). Ce second réglage reste très bon pour le HLC (12,0 %) : c'est le meilleur compromis. La V1 avait trouvé exactement les deux mêmes zones (p ≈ 0,63 et 0,74 h pour le HLC, p ≈ 0,77 et 1,75 h pour les τ). La puissance n'a d'effet que sur $HLC_{ext}$, et cet effet est faible.

### 2. Quelle durée d'essai ?

![Durée de l'essai](docs/figures/results_duration.png)

Chaque heure d'essai en plus aide. En 2 h, on n'obtient presque rien sur le HLC (R² 0,08). À 8 h, on atteint 0,30 (modèle des études, 400 000 simulations). Les τ sont plus faciles à obtenir tôt (R² 0,20 dès 2 h), car la forme de la montée en température dépend directement de l'inertie.

### 3. Quel capteur ?

![Résolution du capteur](docs/figures/results_sensor.png)

Un capteur 10 fois plus précis (0,01 °C) fait passer le R² du HLC de 0,30 à 0,39, et celui des τ de 0,39 à 0,46. C'est un gain du même ordre que de passer de 4 h à 8 h d'essai.

*Et l'énergie injectée ?* Donner aussi au CNN l'énergie cumulée $\int U\,dt$ fait passer le R² du HLC de 0,30 à 0,33. C'est l'ajout le plus utile parmi ceux testés : il explique l'essentiel de l'écart avec la V1.

## Recommandations

1. **Chauffer souvent, par créneaux longs** : probabilité d'être allumé autour de 0,8 et créneaux de 1,5 à 2 h. C'est le meilleur compromis entre le HLC (12,0 %) et les τ (12,8 %). Il faut surtout éviter de combiner un chauffage rare et des créneaux courts (jusqu'à 14,7 % et 16,5 %). La puissance peut rester basse (4 à 5 kW) : aucune perte de précision, et même un léger gain sur $HLC_{ext}$.
2. **Garder l'essai de 8 h**, et ne jamais descendre sous 4 h : en dessous, le HLC n'est plus mesurable.
3. **Si possible, un capteur à 0,01 °C** : c'est le gain le plus simple à obtenir sur les trois familles.
4. **Pour $HLC_{mit}$, changer l'essai, pas le modèle** : mesurer la température du logement voisin, ou le chauffer aussi, pour séparer les deux chemins de chaleur.

## Limites

- **Simulations uniquement**, avec une seule météo et un seul type de bâtiment : la transposition à un bâtiment réel reste à valider.
- **Un seul entraînement par configuration** : les petits écarts entre études (moins de 0,02 de R²) ne sont pas significatifs.
- **Les études utilisent 400 000 simulations** (pour tenir dans le temps de calcul) : elles comparent des configurations entre elles. Leurs chiffres absolus ne sont pas ceux du modèle final.
- **Le modèle final n'utilise que $T$ et $U$** : ajouter l'énergie cumulée en entrée gagnerait environ 0,03 de R² sur le HLC (voir la comparaison V1 / V2). C'est la première amélioration à faire.
- **La précision reste limitée** (R² 0,4 à 0,7, hors $HLC_{mit}$) : une partie de l'erreur vient de l'essai (bâtiments indiscernables), pas du modèle.

## Structure du projet

```
.
├── src/thermid/
│   ├── util_assessement.py     # Loader fourni par coEnergy (inchangé)
│   ├── data.py                 # Chargement, cache NumPy, découpage train / val / test
│   ├── features.py             # Capteur 0,1 °C, courbes d'entrée, indices de la baseline
│   ├── model.py                # Baselines, CNN, tête physique, perte
│   ├── train.py                # Entraînement et prédiction
│   ├── evaluate.py             # Métriques, influence des réglages de l'essai
│   ├── eda.py                  # Analyse exploratoire
│   └── plots.py                # Figures
├── scripts/                    # Une commande par étape (voir ci-dessous)
├── configs/
│   ├── final.yaml              # Modèle final
│   └── studies/                # Études : capteur, durée de l'essai, entrée énergie
├── notebooks/
│   ├── report.ipynb            # Rapport exécutable
│   └── kaggle_train.ipynb      # Exécution sur GPU Kaggle
├── tests/                      # Tests unitaires
├── rapport/rapport.tex         # Rapport écrit (LaTeX), même contenu que ce README
├── docs/figures/               # Figures
├── artifacts/                  # Résultats (métriques, historiques, poids du modèle)
├── pyproject.toml
└── uv.lock
```

## Comment exécuter le code

Le projet utilise `uv` pour gérer l'environnement (versions figées dans `uv.lock`). Voici les commandes pour lancer les différentes étapes :

```bash
# 1. Installer les dépendances
uv sync

# 2. Télécharger les données et construire le cache
uv run python scripts/download_data.py          # 40 fichiers depuis le Drive coEnergy (≈ 4 Go)
uv run python scripts/build_cache.py

# 3. Figures d'exploration des données
uv run python scripts/make_eda_figures.py

# 4. Entraîner le modèle final et les études
uv run python scripts/train.py --config configs/final.yaml
uv run python scripts/train.py --config configs/studies/study_base.yaml   # etc.

# 5. Baselines
uv run python scripts/run_baselines.py

# 6. Figures et tables de résultats
uv run python scripts/analyze.py

# 7. Ouvrir le rapport
uv run jupyter lab notebooks/report.ipynb

# Tests
uv run pytest
```

Les réglages (capteur, durée de l'essai, taille du réseau, nombre d'époques) se modifient dans les fichiers de `configs/`. Sans GPU, le notebook `notebooks/kaggle_train.ipynb` exécute les étapes 2 à 6 sur Kaggle (≈ 1 h 30).
