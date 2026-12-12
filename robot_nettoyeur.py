"""Robot nettoyeur - code du notebook robot_nettoyeur.ipynb.
Installation : python -m pip install -r requirements.txt
Exécution : python robot_nettoyeur.py
"""

# %% Le robot nettoyeur

# %% 1. Modélisation et codage

# %% 1.2. Transitions et schéma du MDP

# %% 1.3. Construction de P et R

# %%
# À exécuter seulement si les bibliothèques ne sont pas installées :
# %pip install numpy matplotlib pymdptoolbox

import numpy as np
import matplotlib.pyplot as plt
import mdptoolbox, mdptoolbox.util
from pathlib import Path

np.set_printoptions(precision=4, suppress=True)
etats = ["LD", "LC", "CD", "CC", "O"]
actions = ["nettoyer", "charger"]

# %%
def creer_mdp(e, eps, pDust, rc, rd, costcrash):
    # Vérification des paramètres du sujet
    assert 0 <= e <= 1 and 0 <= eps <= 1 and 0 <= pDust <= 1
    assert costcrash <= rd < rc

    # Ordre des états : LD, LC, CD, CC, O
    P_nettoyer = np.array([
        [(1-e)*eps, (1-e)*(1-eps), 0, 0, e],
        [0,         1-e,          0, 0, e],
        [eps,       1-eps,        0, 0, 0],
        [0,         1,            0, 0, 0],
        [0,         0,            0, 0, 1]
    ])

    P_charger = np.array([
        [0, 0, 1,     0,       0],
        [0, 0, pDust, 1-pDust, 0],
        [0, 0, 1,     0,       0],
        [0, 0, pDust, 1-pDust, 0],
        [0, 0, 0,     0,       1]
    ])

    P = np.array([P_nettoyer, P_charger])

    # Récompense de l'état courant, identique pour les deux actions
    R = np.array([
        [rd,        rd],
        [rc,        rc],
        [rd,        rd],
        [rc,        rc],
        [costcrash, costcrash]
    ], dtype=float)

    mdptoolbox.util.check(P, R)
    return P, R

# %%
rc = 5
rd = 0
costcrash = -5
eps = 0.1
pDust = 0.1
e = 0.01
gamma = 0.9

P, R = creer_mdp(e, eps, pDust, rc, rd, costcrash)

print("P[0] : nettoyer")
print(P[0])
print("\nP[1] : charger")
print(P[1])
print("\nR : récompenses (nettoyer, charger)")
print(R)

# %%
# Vérification du modèle, comme dans le TP
mdptoolbox.util.check(P, R)
assert np.allclose(P.sum(axis=2), 1)
assert np.all(P >= 0)
assert np.allclose(P[:, 4, :], [0, 0, 0, 0, 1])
print("MDP valide : chaque ligne de P somme à 1 ; O est absorbant.")

# %% 1.4. Policy Iteration

# %%
pi = mdptoolbox.mdp.PolicyIteration(P, R, gamma)
pi.setVerbose()
pi.run()

# %%
# Politique et utilité espérée, dans l'ordre LD, LC, CD, CC, O
print("Politique :", pi.policy)
print("Valeurs   :", np.round(pi.V, 4))

def afficher_resultats(solution):
    print(f"{'État':<6} {'Action':<14} {'Valeur':>10}")
    for i, etat in enumerate(etats):
        action = "indifférent" if etat == "O" else actions[solution.policy[i]]
        print(f"{etat:<6} {action:<14} {solution.V[i]:>10.4f}")

afficher_resultats(pi)

# %% 1.5. Vérification avec Value Iteration

# %%
vi = mdptoolbox.mdp.ValueIterationGS(P, R, gamma,
                                   epsilon=1e-8, max_iter=10000)
vi.run()

print("Policy Iteration :", pi.policy)
print("Value Iteration  :", vi.policy)
print("Écart maximal des valeurs :", np.max(np.abs(np.array(pi.V) - vi.V)))
assert pi.policy == vi.policy
assert np.allclose(pi.V, vi.V, atol=1e-6, rtol=0)

# %% 2. Analyse des résultats

# %%
P_fort, R_fort = creer_mdp(0.8, eps, 0.1, rc, rd, costcrash)
pi_fort = mdptoolbox.mdp.PolicyIteration(P_fort, R_fort, gamma)
pi_fort.run()
afficher_resultats(pi_fort)

# %% b) Probabilité de panne faible

# %%
P_faible, R_faible = creer_mdp(0.01, eps, 0.1, rc, rd, costcrash)
pi_faible = mdptoolbox.mdp.PolicyIteration(P_faible, R_faible, gamma)
pi_faible.run()
afficher_resultats(pi_faible)

# %%
def politique_courte(solution):
    return " ".join("N" if a == 0 else "C" for a in solution.policy[:4]) + " —"

print("   e    LD LC CD CC O")
for e_test in [0, 0.01, 0.03, 0.05, 0.1, 0.5, 0.8, 1]:
    P_test, R_test = creer_mdp(e_test, eps, 0.1, rc, rd, costcrash)
    solution = mdptoolbox.mdp.PolicyIteration(P_test, R_test, gamma)
    solution.run()
    print(f"{e_test:5.2f}   {politique_courte(solution)}")

# %% B) Influence de la poussière

# %%
print("pDust   LD LC CD CC O      V(LD)     V(LC)")
for poussiere in [0, 0.1, 0.3, 0.4, 0.8, 1]:
    P_test, R_test = creer_mdp(0.01, eps, poussiere, rc, rd, costcrash)
    solution = mdptoolbox.mdp.PolicyIteration(P_test, R_test, gamma)
    solution.run()
    print(f"{poussiere:5.2f}   {politique_courte(solution)}"
          f"     {solution.V[0]:8.4f}  {solution.V[1]:8.4f}")

# %%
# Ce changement dépend aussi du risque de panne.
print("Risque élevé : e = 0.8")
print("pDust   LD LC CD CC O")
for poussiere in [0.1, 0.8, 1]:
    P_test, R_test = creer_mdp(0.8, eps, poussiere, rc, rd, costcrash)
    solution = mdptoolbox.mdp.PolicyIteration(P_test, R_test, gamma)
    solution.run()
    print(f"{poussiere:5.2f}   {politique_courte(solution)}")

# %% Lecture graphique des changements de politique

# %%
valeurs_e = np.linspace(0, 0.1, 101)
valeurs_poussiere = np.linspace(0, 1, 101)
politiques_e = []
politiques_poussiere = []

for e_test in valeurs_e:
    P_test, R_test = creer_mdp(e_test, eps, 0.1, rc, rd, costcrash)
    solution = mdptoolbox.mdp.PolicyIteration(P_test, R_test, gamma)
    solution.run()
    politiques_e.append(solution.policy)

for poussiere in valeurs_poussiere:
    P_test, R_test = creer_mdp(0.01, eps, poussiere, rc, rd, costcrash)
    solution = mdptoolbox.mdp.PolicyIteration(P_test, R_test, gamma)
    solution.run()
    politiques_poussiere.append(solution.policy)

politiques_e = np.array(politiques_e)
politiques_poussiere = np.array(politiques_poussiere)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
for i, style in [(0, "-"), (1, "--")]:
    axes[0].step(valeurs_e, politiques_e[:, i], where="post",
                 linestyle=style, label=etats[i])
    axes[1].step(valeurs_poussiere, politiques_poussiere[:, i], where="post",
                 linestyle=style, label=etats[i])

axes[0].set_title("Risque de panne (pDust = 0,1)")
axes[0].set_xlabel("e")
axes[1].set_title("Poussière (e = 0,01)")
axes[1].set_xlabel("pDust")
for ax in axes:
    ax.set_yticks([0, 1], ["Nettoyer", "Charger"])
    ax.set_ylim(-0.15, 1.15)
    ax.set_ylabel("Action optimale")
    ax.grid(alpha=0.25)
    ax.legend(loc="center right")

Path("resultats").mkdir(exist_ok=True)
fig.savefig("resultats/influence_parametres.png", dpi=180)
plt.show()
