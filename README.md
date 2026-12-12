# Robot nettoyeur : décider avec un MDP

**Quand un robot doit-il nettoyer, et quand doit-il retourner se charger ?** Ce projet étudie cette décision lorsque le nettoyage peut échouer, que la batterie peut tomber en panne et que le salon peut se salir pendant la recharge.

Le problème est modélisé par un **processus de décision markovien (MDP)**. Une politique optimale indique l'action à choisir dans chaque état pour maximiser les récompenses cumulées actualisées. L'étude montre comment cette politique évolue lorsque le risque de panne et la poussière augmentent.

**Python · NumPy · pymdptoolbox · Matplotlib**

[Notebook exécuté](robot_nettoyeur.ipynb) · [Code Python](robot_nettoyeur.py) · [Rapport de 3 pages](output/pdf/rapport_robot_nettoyeur_APEDOH_JANATI.pdf)

## Le modèle

Le robot dispose de deux actions : **nettoyer** (`0`) et **charger** (`1`). Les cinq états décrivent sa situation et la propreté du salon :

| État | Situation |
|---|---|
| `LD` | Robot dans le salon, salon sale |
| `LC` | Robot dans le salon, salon propre |
| `CD` | Robot au chargeur, salon sale |
| `CC` | Robot au chargeur, salon propre |
| `O` | Robot hors tension, état absorbant |

![Schéma des transitions pour nettoyer et charger](schema_mdp.png)

- `e` : risque de panne lorsque le robot nettoie depuis le salon.
- `eps` : probabilité d'échec du nettoyage d'un sol sale, en l'absence de panne.
- `pDust` : probabilité qu'un salon propre se salisse pendant la recharge.

Nettoyer depuis le chargeur amène le robot dans le salon sans risque de panne pendant ce pas. Les récompenses dépendent de l'état courant : `rc = 5` si le salon est propre, `rd = 0` s'il est sale et `costcrash = -5` à chaque pas passé hors tension. L'étude utilise un horizon infini, un facteur d'actualisation `gamma = 0.9` et `eps = 0.1`. Ces valeurs sont des choix d'étude, explicités dans le notebook.

## Méthodes mises en œuvre

1. Construire les matrices de transition `P` de forme `(2, 5, 5)` et de récompense `R` de forme `(5, 2)`.
2. Vérifier les probabilités et le caractère absorbant de `O` avec NumPy et `mdptoolbox.util.check`.
3. Calculer une politique optimale avec **Policy Iteration**.
4. Vérifier le cas de référence avec **Value Iteration Gauss-Seidel** (`ValueIterationGS`).
5. Faire varier `e` et `pDust` pour comparer les décisions et les valeurs des états.

Il s'agit de planification avec un modèle de transition connu : les politiques sont calculées par programmation dynamique.

## Résultats

Les autres paramètres restent identiques. Dans `O`, les deux actions sont toujours équivalentes.

| Scénario | `e` | `pDust` | `LD` | `LC` | `CD` | `CC` |
|---|---:|---:|---|---|---|---|
| Risque faible | 0,01 | 0,1 | Nettoyer | Charger | Nettoyer | Nettoyer |
| Risque élevé | 0,8 | 0,1 | Charger | Charger | Nettoyer | Nettoyer |
| Poussière élevée, risque faible | 0,01 | 0,8 | Nettoyer | Nettoyer | Nettoyer | Nettoyer |

**Le résultat principal :** lorsque le risque de panne augmente, le robot préfère recharger avant de nettoyer. Si le risque reste faible et que le salon se salit rapidement, nettoyer devient également préférable dans le salon déjà propre.

Cet effet n'est pas systématique : avec `e = 0.8`, augmenter `pDust` jusqu'à `1` ne change pas la politique prudente. Les décisions dépendent du compromis entre propreté, panne et récompenses futures.

![Influence du risque de panne et de la poussière sur la politique](resultats/influence_parametres.png)

Sur le cas de référence, les deux algorithmes retrouvent la même politique ; l'écart maximal entre leurs valeurs est inférieur à `1e-8`. Le notebook contient les sorties et les vérifications correspondantes.

## Installation et utilisation

Environnement vérifié : **Python 3.12**. Depuis un terminal macOS ou Linux :

```bash
git clone https://github.com/jules009X/robot-nettoyeur-mdp.git
cd robot-nettoyeur-mdp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python robot_nettoyeur.py
```

Le script affiche les matrices, les politiques et les valeurs, puis enregistre le graphique dans `resultats/influence_parametres.png`. Pour une exécution sans fenêtre graphique :

```bash
MPLBACKEND=Agg python robot_nettoyeur.py
```

Le [notebook](robot_nettoyeur.ipynb) se consulte directement sur GitHub : son schéma et ses résultats sont intégrés. Pour le réexécuter localement dans le même environnement :

```bash
python -m pip install jupyterlab
python -m jupyterlab robot_nettoyeur.ipynb
```

Le schéma peut être régénéré avec `python schema_mdp.py`.

## Fichiers

| Fichier | Contenu |
|---|---|
| [`robot_nettoyeur.ipynb`](robot_nettoyeur.ipynb) | Modélisation, code exécuté, analyses et figures |
| [`robot_nettoyeur.py`](robot_nettoyeur.py) | Même calcul sous forme de script |
| [`schema_mdp.py`](schema_mdp.py) | Génération du schéma, exporté en PNG et SVG |
| [`requirements.txt`](requirements.txt) | Versions des dépendances de calcul |
| [`output/pdf/rapport_robot_nettoyeur_APEDOH_JANATI.pdf`](output/pdf/rapport_robot_nettoyeur_APEDOH_JANATI.pdf) | Rapport synthétique de l'étude |

## Cadre et limites

Le modèle comporte cinq états : il ne suit pas un niveau de batterie continu et ne prévoit pas de réparation après une panne. Une politique optimale pour les récompenses actualisées ne garantit pas la survie à long terme : nettoyer continuellement avec `e > 0` conduit à terme à une panne presque sûrement.

Projet réalisé dans le cadre du cours d'IA avancée, par **APEDOH K. S. A. Jules et JANATI Samy**. Les références pédagogiques sont indiquées dans le notebook ; les documents de cours et l'enregistrement audio ne sont pas redistribués.

Documentation : [Python Markov Decision Process Toolbox](https://pymdptoolbox.readthedocs.io/en/latest/api/mdp.html).
