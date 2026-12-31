# Notes pour la soutenance (10 min de présentation + 15 min de questions)

Aide-mémoire pour le groupe ; ce fichier n'est pas un livrable. Les numéros renvoient à `soutenance.pdf`
(13 transparents, puis 10 transparents d'annexe pour les questions).

## Minutage (570 s, soit 30 s de marge sur les 10 minutes)

Le cadre de l'article (transparents 2 à 4) est rappelé en deux minutes ; les deux tiers du temps vont à nos résultats
(transparents 5 et 9 à 13).

| n° | Transparent | Durée | Message à faire passer |
|---|---|---|---|
| 1 | Titre | 10 s | sujet, article, plan en une phrase |
| 2 | Le problème | 40 s | contrainte sur la loi **jointe** ; entropie relative = énergie de la dérive (Girsanov) ; montrer les hypothèses sans les lire |
| 3 | Solution explicite | 50 s | P* = ρ·W, unique ; seule la prochaine observation sachant le passé intervient ; nommer les étapes de la preuve sans les dérouler |
| 4 | Estimateur à noyau, algorithme 1 | 30 s | les poids mesurent la ressemblance avec le passé généré ; aucun entraînement ; écart entre (4.1) imprimée et le code officiel : seulement si on nous le demande |
| 5 | Mélange de ponts browniens | 70 s | notre proposition 2 : l'estimateur rééchantillonne les valeurs d'entraînement ; échantillonneur exact, parent du bootstrap local |
| 6 | Données et validation | 25 s | tout est simulé, la vraie loi est connue ; montrer une ligne du tableau, pas toutes |
| 7 | AR et GARCH | 25 s | mêmes ordres de grandeur que les tableaux 1 et 2 de l'article |
| 8 | fBM | 20 s | indice de Hurst retrouvé ; voisinages vides avec h = 0,05 |
| 9 | Limite 1 : mémorisation | 65 s | l'ESS tombe à 1 dès t10 ; trajectoires recopiées ; les métriques de l'article ne le voient pas |
| 10 | Tentative : choix de (h, K) | 70 s | lire la figure : bleu, à gauche, sur le tiret ; un couple convient pour l'ARCH(2), aucun pour le fBM |
| 11 | Limite 2 : biais d'Euler | 50 s | proposition 3 ; variance gonflée de 28 % avec les réglages officiels ; l'échantillonneur exact le supprime |
| 12 | Couverture sur Heston | 75 s | lire trois lignes du tableau (données, algorithme 1, exact avec les mêmes réglages) ; même conclusion que le tableau 4 de l'article, confirmée 8 fois sur 10 marchés, mais par compensation de deux erreurs ; la couverture apprise ne dépasse pas le delta de Black–Scholes |
| 13 | Discussion | 40 s | ce qui tient, ce qui limite, ce que nous n'avons pas traité ; finir par la phrase de conclusion ci-dessous |

Repères : fin du transparent 5 à 3 min 20 s, du 8 à 4 min 30 s, du 10 à 6 min 45 s, du 12 à 8 min 50 s. En cas de retard, passer le 6 et
le 8 en une phrase chacun ; ne pas raccourcir le 5, le 9 et le 10, qui portent nos résultats.

Répartition possible à trois, en blocs continus : transparents 1–5 (200 s), 6–10 (205 s), 11–13 (165 s).
Chacun doit pouvoir répondre sur l'ensemble (énoncé, §4.1).

### Texte court pour les transparents 2 à 4

**Transparent 2 (40 s).** « On observe M trajectoires d'une série temporelle de loi μ et on veut en simuler de nouvelles. Parmi les
diffusions de volatilité unité, issues de zéro, qui ont la loi μ aux dates d'observation, on choisit la plus proche du brownien, au sens de
l'entropie relative. Par Girsanov, cette entropie est l'énergie de la dérive. Dans le pont de Schrödinger classique, on ne fixe que deux
marginales ; ici on fixe toute la loi jointe, et c'est elle qui porte la dépendance temporelle. »

**Transparent 3 (50 s).** « La solution est explicite et unique : on repondère la mesure de Wiener par ρ, le rapport des densités. Pour
toute loi admissible, l'entropie est celle de P étoile plus un terme positif : cela donne l'optimalité et l'unicité. La dérive est le
gradient du logarithme d'une fonction h qui résout l'équation de la chaleur : c'est la formule d'Itô, puis Girsanov. Enfin, les facteurs
gaussiens futurs se simplifient. Il ne reste que la loi de la prochaine observation sachant le passé, et c'est ce qui rend la dérive
estimable. La preuve complète est dans le rapport. »

**Transparent 4 (30 s).** « On estime cette espérance conditionnelle par une régression à noyau : chaque trajectoire d'entraînement reçoit
un poids, d'autant plus grand que son passé ressemble au passé généré. Il n'y a aucun entraînement. L'algorithme 1 simule ensuite la
diffusion par un schéma d'Euler. Voilà la méthode de l'article ; voici maintenant notre lecture. »

**Phrase de conclusion (transparent 13).** « En résumé, le SBTS à noyau rééchantillonne les données et les relie par des ponts browniens.
Bien réglé, il convient aux processus de Markov d'ordre faible ; sinon, il recopie ou il lisse. »

## Questions probables

| Question | Réponse courte | Où |
|---|---|---|
| Pourquoi H(P\|W) = E[½∫\|α\|²dt] ? | processus de densité, représentation des martingales (cours th. 7.18), Girsanov sans Novikov (cours th. 7.9 et 7.12, comme dans la preuve de la prop. 7.20), localisation | annexe 1 |
| Le cours suppose les mesures équivalentes ; ici seulement P ≪ W ? | D > 0 sur [0, T] P-p.s. (une martingale positive qui touche 0 y reste, et P(D_T = 0) = 0). On arrête aussi en inf{t : D_t ≤ 1/n} : sous P ces temps valent T pour n grand, et la preuve de Girsanov passe telle quelle | annexe 1 |
| Et la réciproque (une dérive d'énergie finie donne P ≪ W) ? | temps d'arrêt τ_n, Girsanov sur [0, τ_n], puis n → ∞ | annexe 1 |
| Pourquoi la solution est-elle unique ? | pour tout P admissible, P ≪ P* avec dP/dP* = L/ρ(π), et en coupant ln L = ln(L/ρ(π)) + ln ρ(π) on obtient H(P\|W) = H(P\|P*) + H(P*\|W) ; égalité ssi P = P* (Jensen strict pour x ln x). L'article passe par Jensen sur la formulation par contrôle, qui donne l'optimalité | transparent 3, annexe 1 |
| Pourquoi des ponts browniens ? | sous W, X = interpolation linéaire des observations + ponts β^(i) (nuls aux deux bouts), indépendants entre eux et de π (cours, prop. 3.8 et 3.14, accroissements indépendants). La densité ρ(π) ne touche que π : E_{P*}[f(π) g(β)] = ∫f dμ · E_W[g(β)], donc sous P* on a π ~ μ et les β^(i) gardent leur loi et leur indépendance | transparent 3 |
| Pourquoi h_i vérifie-t-elle l'équation de la chaleur ? | h_i(t, x) est l'espérance, sous le brownien issu de x en t, d'une fonction de la valeur en t_{i+1} : convolution avec le noyau gaussien | transparent 3 |
| h_i est-elle toujours finie et régulière ? | sur l'intervalle ouvert (t_i, t_{i+1}), oui, pour μ-presque tout passé : l'intégrale est finie en (t_i, x_i) et p(t_{i+1}−t, x, ·)/p(Δt_i, x_i, ·) est bornée dès que t > t_i. En t = t_i, seule la valeur x = x_i est utilisée ; ailleurs elle peut être infinie (loi μ à queues lourdes) | rapport, preuve (c) |
| La dérive explose quand t → t_{i+1} ? | c'est la dérive d'un pont brownien, (y − x)/(t_{i+1} − t) ; le dernier pas d'Euler envoie sur la moyenne pondérée ; poids calculés en logarithme | transparents 4 et 5 |
| La proposition 2 est-elle dans l'article ? | nous ne l'y avons pas vue pour l'estimateur ; elle prolonge P* = ∫ W^x μ(dx). Vérifiée numériquement (fréquences, résidu) | annexe 2, transparent 5 |
| L'échantillonneur exact est-il nouveau ? | non : avec les K dernières valeurs, c'est, aux dates d'observation, le bootstrap local des processus de Markov (Paparoditis et Politis, 2002) ; eux rééchantillonnent une seule série stationnaire, ici on compare M trajectoires à la même date. Ce que nous montrons, c'est que le SBTS à noyau s'y ramène ; il y ajoute les ponts browniens entre les dates | transparent 5, rapport, conséquence (i) |
| Si le générateur recopie, à quoi sert-il ? | la nouveauté vient des changements de trajectoire d'entraînement ; h et K règlent l'équilibre entre copie et lissage | transparents 9 et 10 |
| Pourquoi le test KS ne rejette-t-il jamais contre l'entraînement ? | les valeurs générées sont des valeurs d'entraînement ; contre un échantillon frais la variance de l'écart est 3/M au lieu de 2/M, et un test à 5 % rejette alors dans 17 % des cas en théorie (15,8 % mesurés pour une copie pure) | annexe 8 |
| Pourquoi le CRPS plutôt que le critère de l'article ? | score strictement propre : il note toute la loi conditionnelle, pas seulement sa moyenne ; calcul exact, sans simulation | annexe 8 |
| Pourquoi ne pas s'arrêter au CRPS minimal ? | un score à un pas voit mal la dépendance : pour l'ARCH(2), tirer les valeurs presque indépendamment ne coûte que 2 % de CRPS. D'où le compromis : CRPS à 5 % du minimum, puis structure la plus proche de l'échantillon d'entraînement | transparent 10, annexe 9 |
| Le compromis regarde-t-il la vraie loi ? | non : il utilise le CRPS sur des trajectoires hors échantillon et la structure de l'échantillon d'entraînement. La vraie loi ne sert qu'à normaliser le CRPS (diviser par une constante ne change pas le choix) et à juger le résultat. Avec 2 % ou 10 % au lieu de 5 %, la conclusion est la même | annexe 9 |
| Pourquoi aucun (h, K) ne convient-il pour le fBM ? | sa loi conditionnelle dépend de tout le passé : il faut un grand K, donc un noyau en grande dimension, et M = 1000 trajectoires ne donnent alors aucun voisin (petit h) ou une moyenne floue (grand h) | transparent 10, rapport §5 |
| Pourquoi Heston et pas AAPL ? | énoncé §4.2 : le livrable obligatoire est la validation sur données synthétiques ; vraie loi connue, test indépendant, pas de fuite ; `scripts/real_data.py` existe mais n'est pas utilisé | annexes 4 et 6 |
| Le résultat de couverture dépend-il de la trajectoire d'entraînement ? | l'expérience est répétée sur 10 couples indépendants de trajectoires : l'algorithme 1 bat les données 8 fois (RMSE médiane 1,42 contre 1,51) ; l'échantillonneur exact avec les mêmes réglages est le plus mauvais (1,77) ; avec (h*, K*), il fait presque aussi bien que l'algorithme 1 (1,44), sans bruit d'Euler | annexe 10, rapport tableau 9 |
| Le SBTS donne-t-il donc une bonne couverture ? | pas meilleure que le delta de Black–Scholes à la volatilité d'entraînement (écart-type du PnL 1,42 contre 1,40) : le réseau ne voit que (t, S). L'avantage de l'algorithme 1 est une prime plus stable, parce qu'une partie de la variance générée est le bruit d'Euler, qui ne dépend pas des données (d'un marché à l'autre, l'écart-type de la volatilité générée est de 0,8 point, contre 2,1 pour les données) | transparent 12, annexe 10 |
| D'où vient le maximum de 2,83 avec les données ? | sur ce marché, 2,6 % des fenêtres de test sortent de la plage de prix vue à l'entraînement (0,75 à 1,33) et le réseau extrapole mal ; sur les autres fenêtres l'erreur est de 1,33, et changer la graine n'y change rien. C'est pourquoi le tableau donne des médianes | annexe 10, tableau 9 |
| Pourquoi l'échantillonneur exact donne-t-il une variance de 0,51 ? | avec h = 4 écarts-types quotidiens, une fenêtre calme est proche de tous les passés : le produit de noyaux la favorise | annexe 5 |
| Pourquoi la prime de l'oracle est-elle sous le prix de Black–Scholes à 20 % ? | dérive nulle : P est une mesure martingale et la prime quadratique estime E_P[(S_T − 1)^+] (≈ 3,59 % par Monte-Carlo, 200 000 trajectoires), un prix sans arbitrage. De 3,89 % à 3,59 % : volatilité stochastique, le prix à la monnaie est concave en la variance intégrée. De 3,59 % à 3,47 % : on garde les poids de plus petite perte de validation, et la trajectoire de validation (4 ans) est peu volatile (16 %), ce qui tire la prime vers le bas ; d'où aussi la moyenne de PnL de −0,13 | annexe 5 |
| Pourquoi Δt = 7/252 ? | choix du code officiel ; tant qu'il y a un voisin, la loi exacte n'en dépend pas, seul le bruit d'Euler δ = Δt/N^π en dépend | transparent 11, annexe 6 |
| Qu'avez-vous fait avec un LLM ? | le code, les dérivations et la rédaction ont été préparés avec l'aide de Claude (indiqué dans le rapport et le README) ; chaque membre doit savoir refaire les preuves et expliquer le code | rapport, « Sources et outils » |

## À savoir refaire au tableau

1. Les quatre étapes du théorème 1 (rapport, §2), en particulier la simplification des facteurs gaussiens.
2. La preuve de la proposition 2 : ĥ somme de noyaux de la chaleur, h-transformée de Doob, densité du pont brownien.
3. La proposition 3 : dérive linéaire −y/(v + τ), produit télescopique du schéma d'Euler.
4. Dans le code : `sbts/core.py` (`_euler_batch`, `generate_exact`) et `sbts/hedging.py` (`loss_and_grad`).
