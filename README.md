# SBTS — génération de séries temporelles par pont de Schrödinger

Projet de semestre **MAP552 — Stochastic Models for Finance** (École polytechnique, 2026–2027), sujet **3a** :
M. Hamdouche, P. Henry-Labordère, H. Pham, *Nonparametric generative modeling for time series via Schrödinger bridge*,
Journal of Machine Learning Research 27(58):1–23, 2026 ([article](https://jmlr.org/papers/v27/23-1162.html)).

Auteurs : Yiran Xu, Yuhao Tong, Jinyang Wu.

Ce dépôt contient le code qui produit **toutes** les figures, tous les tableaux et tous les nombres du rapport
(`report/rapport.pdf`) et des transparents (`slides/soutenance.pdf`) :

1. une implémentation NumPy vectorisée de l'algorithme 1 de l'article (dérive à noyau (4.1) + schéma d'Euler) ;
2. la reproduction des expériences synthétiques de l'article (AR §5.2, GARCH §5.4, fBM §5.5) ;
3. nos ajouts pour l'étape (iii) : un échantillonneur exact sans discrétisation (rapport, proposition 2), la formule du
   biais d'Euler (proposition 3), des diagnostics de mémorisation, le choix de la fenêtre `h` et de l'ordre markovien `K`
   hors échantillon (score à un pas, puis structure temporelle), et la couverture profonde (§5.6) sur un marché **simulé**
   (Black–Scholes, Heston), répétée sur dix trajectoires d'entraînement indépendantes.

Toutes les données sont **synthétiques** et générées par le dépôt lui-même (graines fixées) ; aucune donnée externe n'est
nécessaire. Les numéros d'équations renvoient à la version JMLR de l'article.

## Installation

```bash
git clone https://github.com/xu-yiran/sbts-map552.git
cd sbts-map552
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tests/test_sbts.py
```

La dernière commande lance les 10 tests (moins d'une minute). Sous Windows, l'environnement se crée avec
`py -m venv .venv` et s'active avec `.venv\Scripts\activate`.

Avec conda (Anaconda, Miniconda ou Miniforge), sans `.venv` :

```bash
conda create -n sbts python=3.12 -y
conda activate sbts
pip install -r requirements.txt
```

Python ≥ 3.10. Sous macOS et sur la plupart des Linux, la commande s'appelle `python3` (il n'y a pas de `python`) ;
une fois l'environnement activé, `python` et `python3` désignent tous deux le Python de l'environnement. Si
`python3 --version` affiche 3.9 (version fournie par Apple), utiliser conda ou installer un Python plus récent.
Aucune bibliothèque d'apprentissage profond n'est requise : le petit réseau de couverture est écrit en
NumPy (`sbts/hedging.py`), gradient vérifié par différences finies dans les tests.

## Tout régénérer

```bash
python run_all.py
make report slides
```

La première commande refait tous les calculs et écrit dans `results/` (65 min sur un Apple M1 Max, dont 38 pour `exp07` ;
`results/manifest.json` donne la durée de chaque script). La seconde recompile `report/rapport.pdf` et
`slides/soutenance.pdf` avec latexmk et XeLaTeX (pdfLaTeX et LuaLaTeX conviennent aussi) ; `make all` enchaîne les deux.

Pour vérifier la chaîne en quelques minutes : `python run_all.py --quick` (petits échantillons). Les sorties rapides vont
dans `results_quick/` et ne modifient donc pas les nombres du rapport. Un script peut être lancé seul :
`python experiments/exp03_fbm.py`.

Les sources LaTeX ne contiennent aucun résultat numérique écrit à la main : elles lisent
`results/tables/*.tex` (tableaux), `results/numbers/*.tex` (macros pour les nombres cités dans le texte) et
`results/figures/*.pdf`.

| Élément du rapport | Script | Sorties dans `results/` |
|---|---|---|
| Tableau 3 (contrôles de validation), tableau 4 (biais d'Euler), figure 1 | `experiments/exp04_validation.py` | `tab_validation`, `tab_euler_bias`, `fig_validation` |
| Tableau 5 (AR, tableaux 1–2 de l'article), figure 2 | `experiments/exp01_ar_toy.py` | `tab_ar_marginals`, `tab_ar_corr`, `fig_ar_pairs` |
| Figure 3 (GARCH, figures 3–5 de l'article) | `experiments/exp02_garch.py` | `fig_garch` |
| Tableau 6 et figure 4 (fBM, figures 6–8 de l'article) | `experiments/exp03_fbm.py` | `tab_fbm`, `fig_fbm` |
| Tableau 7 et figure 5 (dégénérescence, mémorisation, choix de `h` et `K`) | `experiments/exp05_dimension.py` | `tab_dimension`, `fig_dimension` |
| Tableau 8 et figure 6 (couverture profonde sur marché simulé) | `experiments/exp06_hedging.py` | `tab_hedging`, `fig_hedging` |
| Tableau 9 (tableau 8 répété sur dix trajectoires d'entraînement indépendantes) | `experiments/exp07_robustness.py` | `tab_robustness` |

Les tableaux 1 et 2 du rapport (réglages et modèles simulés) sont descriptifs et écrits dans `report/rapport.tex`.
Le fichier `results/manifest.json` enregistre la durée de chaque script et les versions de Python et des bibliothèques
utilisées pour les résultats fournis.

## Organisation

```
sbts/
  core.py        generate() : algorithme 1 ; generate_exact() : échantillonneur exact (mélange de ponts browniens)
  data.py        modèles simulés : AR, GARCH/ARCH, fBM, brownien, Black–Scholes, Heston ; fenêtres glissantes
  metrics.py     métriques de l'article (KS, quantiles, corrélations, variation quadratique, Hurst)
                 et diagnostics ajoutés (distance au plus proche, taux de changement, CRPS)
  selection.py   score hors échantillon des lois prédictives à un pas sur une grille (h, K)
  hedging.py     prix et delta de Black–Scholes ; couverture profonde en NumPy (MLP 3×8, SiLU, Adam)
  utils.py       style des figures, écriture des tableaux et des macros LaTeX
experiments/     un script par groupe de figures et de tableaux (voir ci-dessus)
tests/           tests de non-régression et contrôles à réponse connue
scripts/         real_data.py : même chaîne sur des prix réels (optionnel, non utilisé dans le rapport)
report/          rapport.tex, rapport.pdf
slides/          soutenance.tex, soutenance.pdf ; notes_orales.md (minutage et questions probables, hors livrable)
auteurs.tex      noms des membres du groupe, lus par le rapport et les transparents
results/         figures, tableaux, nombres et journaux produits par run_all.py (versionnés)
run_all.py, Makefile, requirements.txt
```

## Données

Aucune donnée de marché n'est utilisée. L'énoncé du projet fixe comme livrable obligatoire la méthodologie et sa
validation sur données synthétiques ; nous nous y tenons, ce qui permet en plus de comparer chaque générateur à la
**vraie** loi (échantillons « frais », lois conditionnelles exactes, prix de Black–Scholes). Chaque jeu de données est
simulé par une fonction de `sbts/data.py` avec une graine explicite :

| Jeu de données | Fonction | Définition | Utilisé dans |
|---|---|---|---|
| AR jouet (§5.2) | `ar_toy` | X₁ = 0,7 + ε₁, X₂ = −X₁ + ε₂, X₃ = −X₂ + √\|X₁\| + ε₃ ; écarts-types 0,1 ; 0,05 ; 0,05 | exp01, exp04 |
| « GARCH » (§5.4) | `garch_paper` | X_{i+1} = σ_{i+1} ε_{i+1}, σ²_{i+1} = 5 + 0,4 X_i² + 0,1 X_{i−1}², ε d'écart-type 0,1, 50 pas de chauffe (code officiel) | exp02, exp05 |
| ARCH(2) marqué | `garch_paper(a0=0.05, eps_std=1)` | même récurrence avec σ² = 0,05 + 0,4 X_i² + 0,1 X_{i−1}², ε ~ N(0, 1) | exp05 |
| fBM, H = 0,1 (§5.5) | `fbm` | vecteur gaussien exact sur t_i = i/60, par factorisation de Cholesky de la covariance | exp03, exp05 |
| Brownien | `brownian` | accroissements N(0, Δt) | exp04 |
| Black–Scholes | `gbm` | S exact, σ = 20 %, dérive nulle, 60 jours | exp06 (A) |
| Heston | `heston_paths` | κ = 4, θ = 0,04, ξ = 0,5, ρ = −0,7, dérive nulle ; Euler à troncature complète, 8 sous-pas par jour ; v₀ tiré dans la loi stationnaire | exp06 (B), exp07 |

Les graines, tailles d'échantillon et réglages sont en tête de chaque script de `experiments/`. Avec les mêmes versions
des bibliothèques, deux exécutions donnent les mêmes nombres ; d'une machine à l'autre, les dernières décimales peuvent
changer (BLAS), et les temps de calcul cités varient.

**Données réelles (optionnel).** `scripts/real_data.py` applique la même chaîne à des prix quotidiens téléchargés sur
Yahoo Finance (`pip install yfinance`) ou lus dans un CSV, avec un découpage chronologique sans fuite :

```bash
python scripts/real_data.py --ticker AAPL --start 2010-01-01 --end 2020-01-30
python scripts/real_data.py --csv prix.csv
```

Le fichier CSV doit contenir les colonnes `Date` et `Close`.

Ce script n'a été vérifié que sur un fichier de prix simulés (pas d'accès à Yahoo Finance dans l'environnement de
préparation) ; ses résultats ne figurent pas dans le rapport.

## Utiliser le générateur

```python
from sbts import generate, generate_exact
from sbts.data import ar_toy

X = ar_toy(1000, rng=1)                                   # (M, N+1) ; la colonne 0 est le départ commun x_0 = 0
res = generate(X, n_paths=1000, dt=7/252, h=0.05, n_euler=100, seed=2)      # algorithme 1 de l'article
res.paths    # (1000, N+1) trajectoires générées
res.ess      # (1000, N) taille d'échantillon effective des poids du noyau sur chaque intervalle
res.empty    # (1000, N) True si tous les poids sont nuls (noyau à support compact)
ex = generate_exact(X, n_paths=1000, h=0.05, dt=7/252, seed=3)              # sans schéma d'Euler
ex.indices   # (1000, N) trajectoire d'entraînement recopiée à chaque date
```

Options : `window=K` (ne conditionner que par les K dernières valeurs), `kernel="gaussian"`, `anchor="data"`
(formule (4.1) telle qu'imprimée, voir ci-dessous), `empty="gaussian"`, `keep_fine=True` (grille d'Euler complète).

## Choix repris du code officiel

L'article laisse plusieurs réglages implicites ; nous suivons le notebook officiel
([hamdouchm/SBTimeSeries](https://github.com/hamdouchm/SBTimeSeries)) et signalons les écarts dans le rapport.

| Point | Article | Code officiel (retenu) |
|---|---|---|
| Pas d'observation Δt | algorithme 1 écrit avec Δt = 1 | 7/252 (AR, GARCH, fBM), 2/252 (AAPL) |
| Ancrage de F_i | (4.1) imprime X^m_{t_i} | valeur générée x_i, comme dans (3.6) ; `anchor="data"` reproduit (4.1) |
| Bruit du GARCH | ε ~ N(0, 0,1) | écart-type 0,1, 50 pas de chauffe |
| Fenêtre pour le fBM | h = 0,05 | h = 0,1 (les deux sont exécutés) |
| Aucun voisin (poids tous nuls) | non précisé | dérive nulle : la trajectoire fait un pas brownien |
| Réseau de couverture | non précisé | (t, S) → 3 couches de 8 unités, activation swish/SiLU, Adam |

## Sources externes et outils

- **Article étudié** : Hamdouche, Henry-Labordère, Pham (2026), JMLR 27(58).
- **Code officiel** de l'article, [hamdouchm/SBTimeSeries](https://github.com/hamdouchm/SBTimeSeries) (C++/TensorFlow) :
  consulté pour les réglages listés ci-dessus et pour l'architecture du réseau ; aucun code n'en est copié.
- **Article compagnon** : Alouadi, Barreau, Carlier, Pham (2025), *Robust time series generation via Schrödinger Bridge:
  a comprehensive evaluation*, arXiv:2503.02943, et son code [alexouadi/SBTS](https://github.com/alexouadi/SBTS) :
  consultés pour l'ordre markovien ; aucun code n'en est copié.
- Bootstrap local, dont l'échantillonneur exact d'ordre `K` est une variante (rapport, conséquence (i)) : Paparoditis et
  Politis (2002). CRPS : Gneiting et Raftery (2007). Couverture profonde : Buehler, Gonon, Teichmann, Wood (2019). Modèle de Heston (1993),
  schéma à troncature complète : Lord, Koekkoek, van Dijk (2010). Adam : Kingma et Ba (2015).
- Bibliothèques : NumPy, SciPy, pandas, Matplotlib. Aucune donnée externe.
- **Assistance d'un LLM** : le code, les dérivations et la rédaction ont été préparés avec l'aide de Claude
  (Anthropic), comme l'autorise le §4.1 de l'énoncé. Chaque membre du groupe doit pouvoir expliquer chaque dérivation et
  chaque fonction pendant la soutenance.

Les références complètes sont dans la bibliographie du rapport.
