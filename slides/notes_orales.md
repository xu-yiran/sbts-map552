# Notes pour la soutenance (10 min de présentation + 15 min de questions)

Aide-mémoire pour le groupe ; ce fichier n'est pas un livrable. Les numéros renvoient à `soutenance.pdf`
(13 transparents, puis 8 transparents d'annexe pour les questions).

## Minutage (600 s)

| n° | Transparent | Durée | Message à faire passer |
|---|---|---|---|
| 1 | Titre | 10 s | sujet, article, plan en une phrase |
| 2 | Le problème | 55 s | contrainte sur la loi **jointe** ; entropie relative = énergie de la dérive (Girsanov) |
| 3 | Solution explicite | 70 s | P* = ρ·W ; quatre étapes ; seule la prochaine observation sachant le passé intervient |
| 4 | Estimateur à noyau, algorithme 1 | 45 s | Nadaraya–Watson, aucun entraînement ; écart entre (4.1) imprimée et le code officiel |
| 5 | Mélange de ponts browniens | 60 s | notre proposition 2 : l'estimateur rééchantillonne les valeurs d'entraînement ; échantillonneur exact |
| 6 | Données et validation | 40 s | tout est simulé, la vraie loi est connue ; contrôles à réponse connue |
| 7 | AR et GARCH | 40 s | mêmes ordres de grandeur que les tableaux 1 et 2 de l'article |
| 8 | fBM | 30 s | indice de Hurst retrouvé ; voisinages vides avec h = 0,05 |
| 9 | Limite 1 : mémorisation | 60 s | l'ESS tombe à 1 dès t10 ; trajectoires recopiées ; les métriques de l'article ne le voient pas |
| 10 | Tentative : choix de (h, K) | 55 s | CRPS hors échantillon sans simulation ; petit h recopie, grand h lisse ; résolu en partie seulement |
| 11 | Limite 2 : biais d'Euler | 50 s | proposition 3 ; variance gonflée de 28 % avec les réglages officiels ; l'échantillonneur exact le supprime |
| 12 | Couverture sur Heston | 55 s | même conclusion que le tableau 4 de l'article, mais par compensation de deux erreurs |
| 13 | Discussion | 30 s | ce qui tient, ce qui limite, ce que nous n'avons pas traité |

Répartition possible à trois : transparents 2–5 (théorie), 6–8 et 11 (code, validation, reproduction), 9–10 et 12–13 (limites).
Chacun doit pouvoir répondre sur l'ensemble (énoncé, §4.1).

## Questions probables

| Question | Réponse courte | Où |
|---|---|---|
| Pourquoi H(P\|W) = E[½∫\|α\|²dt] ? | processus de densité, représentation des martingales (cours th. 7.18), Girsanov sans Novikov (cours th. 7.9 et 7.12, comme dans la preuve de la prop. 7.20), localisation | annexe 1 |
| Le cours suppose les mesures équivalentes ; ici seulement P ≪ W ? | D > 0 sur [0, T] P-p.s. (une martingale positive qui touche 0 y reste, et P(D_T = 0) = 0). On arrête aussi en inf{t : D_t ≤ 1/n} : sous P ces temps valent T pour n grand, et la preuve de Girsanov passe telle quelle | annexe 1 |
| Et la réciproque (une dérive d'énergie finie donne P ≪ W) ? | temps d'arrêt τ_n, Girsanov sur [0, τ_n], puis n → ∞ | annexe 1 |
| Pourquoi la solution est-elle unique ? | pour tout P admissible, P ≪ P* avec dP/dP* = L/ρ(π), et en coupant ln L = ln(L/ρ(π)) + ln ρ(π) on obtient H(P\|W) = H(P\|P*) + H(P*\|W) ; égalité ssi P = P* (Jensen strict pour x ln x). L'article passe par Jensen sur la formulation par contrôle, qui donne l'optimalité | transparent 3, annexe 1 |
| Pourquoi des ponts browniens ? | sous W, X = interpolation linéaire des observations + ponts β^(i) (nuls aux deux bouts), indépendants entre eux et de π (cours, prop. 3.8 et 3.14, accroissements indépendants). La densité ρ(π) ne touche que π : E_{P*}[f(π) g(β)] = ∫f dμ · E_W[g(β)], donc sous P* on a π ~ μ et les β^(i) gardent leur loi et leur indépendance | transparent 3 |
| Pourquoi h_i vérifie-t-elle l'équation de la chaleur ? | h_i(t, x) est l'espérance, sous le brownien issu de x en t, d'une fonction de la valeur en t_{i+1} : convolution avec le noyau gaussien | transparent 3 |
| La dérive explose quand t → t_{i+1} ? | c'est la dérive d'un pont brownien, (y − x)/(t_{i+1} − t) ; le dernier pas d'Euler envoie sur la moyenne pondérée ; poids calculés en logarithme | transparents 4 et 5 |
| La proposition 2 est-elle dans l'article ? | nous ne l'y avons pas vue pour l'estimateur ; elle prolonge P* = ∫ W^x μ(dx). Vérifiée numériquement (fréquences, résidu) | annexe 2, transparent 5 |
| Si le générateur recopie, à quoi sert-il ? | la nouveauté vient des changements de trajectoire d'entraînement ; h et K règlent le compromis entre copie et lissage | transparents 9 et 10 |
| Pourquoi le test KS ne rejette-t-il jamais contre l'entraînement ? | les valeurs générées sont des valeurs d'entraînement ; contre un échantillon frais la variance de l'écart est 3/M au lieu de 2/M | annexe 8 |
| Pourquoi le CRPS plutôt que le critère de l'article ? | score strictement propre : il note toute la loi conditionnelle, pas seulement sa moyenne ; calcul exact, sans simulation | annexe 8 |
| Pourquoi Heston et pas AAPL ? | énoncé §4.2 : le livrable obligatoire est la validation sur données synthétiques ; vraie loi connue, test indépendant, pas de fuite ; `scripts/real_data.py` existe mais n'est pas utilisé | annexes 4 et 6 |
| Pourquoi l'échantillonneur exact donne-t-il une variance de 0,51 ? | avec h = 4 écarts-types quotidiens, une fenêtre calme est proche de tous les passés : le produit de noyaux la favorise | annexe 5 |
| Pourquoi la prime de l'oracle est-elle sous le prix de Black–Scholes à 20 % ? | dérive nulle : P est une mesure martingale et la prime quadratique estime E_P[(S_T − 1)^+] (≈ 3,59 % par Monte-Carlo, 200 000 trajectoires), un prix sans arbitrage. De 3,89 % à 3,59 % : volatilité stochastique, le prix à la monnaie est concave en la variance intégrée. De 3,59 % à 3,47 % : on garde les poids de plus petite perte de validation, et la trajectoire de validation (4 ans) est peu volatile (16 %), ce qui tire la prime vers le bas ; d'où aussi la moyenne de PnL de −0,13 | annexe 5 |
| Pourquoi Δt = 7/252 ? | choix du code officiel ; la loi exacte n'en dépend pas, seul le bruit d'Euler δ = Δt/N^π en dépend | transparent 11, annexe 6 |
| Qu'avez-vous fait avec un LLM ? | le code, les dérivations et la rédaction ont été préparés avec l'aide de Claude (indiqué dans le rapport et le README) ; chaque membre doit savoir refaire les preuves et expliquer le code | rapport, « Sources et outils » |

## À savoir refaire au tableau

1. Les quatre étapes du théorème 1 (rapport, §2), en particulier la simplification des facteurs gaussiens.
2. La preuve de la proposition 2 : ĥ somme de noyaux de la chaleur, h-transformée de Doob, densité du pont brownien.
3. La proposition 3 : dérive linéaire −y/(v + τ), produit télescopique du schéma d'Euler.
4. Dans le code : `sbts/core.py` (`_euler_batch`, `generate_exact`) et `sbts/hedging.py` (`loss_and_grad`).
