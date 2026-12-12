"""Dessine les transitions du robot nettoyeur (une action par panneau)."""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path as Trace


POSITIONS = {
    "LD": (-1.0, 1.2),
    "LC": (1.0, 1.2),
    "CD": (-1.0, -0.9),
    "CC": (1.0, -0.9),
    "O": (0.0, 3.15),
}
RAYON = 0.36
BLEU = "#275D80"
VERT = "#28735E"


def etiquette(ax, x, y, texte, couleur, taille=12):
    ax.text(
        x, y, texte, ha="center", va="center", fontsize=taille,
        color=couleur, zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.2},
    )


def fleche(ax, depart, arrivee, texte, label, couleur):
    debut = np.array(POSITIONS[depart])
    fin = np.array(POSITIONS[arrivee])
    direction = (fin - debut) / np.linalg.norm(fin - debut)
    ax.add_patch(FancyArrowPatch(
        debut + (RAYON + 0.015) * direction,
        fin - (RAYON + 0.025) * direction,
        arrowstyle="-|>", mutation_scale=15, linewidth=1.7,
        color=couleur, zorder=2,
    ))
    etiquette(ax, *label, texte, couleur)


def boucle(ax, etat, cote, texte, label, couleur):
    x, y = POSITIONS[etat]
    # Une courbe de Bézier quitte le bord du nœud et y revient.
    if cote == "gauche":
        sommets = [(x-.27, y+.24), (x-1.13, y+.84),
                   (x-1.13, y-.84), (x-.27, y-.24)]
    elif cote == "droite":
        sommets = [(x+.27, y-.24), (x+1.13, y-.84),
                   (x+1.13, y+.84), (x+.27, y+.24)]
    elif cote == "haut":
        sommets = [(x-.24, y+.27), (x-.85, y+1.08),
                   (x+.85, y+1.08), (x+.24, y+.27)]
    else:
        sommets = [(x+.24, y-.27), (x+.85, y-1.08),
                   (x-.85, y-1.08), (x-.24, y-.27)]
    trace = Trace(sommets, [Trace.MOVETO, Trace.CURVE4,
                           Trace.CURVE4, Trace.CURVE4])
    ax.add_patch(FancyArrowPatch(
        path=trace, arrowstyle="-|>", mutation_scale=15,
        linewidth=1.7, color=couleur, zorder=2,
    ))
    etiquette(ax, *label, texte, couleur)


def panneau(ax, titre, couleur):
    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-2.1, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titre, fontsize=16, fontweight="bold", color=couleur, pad=16)
    for etat, (x, y) in POSITIONS.items():
        fond = "#F1F1F1" if etat == "O" else "white"
        ax.add_patch(Circle((x, y), RAYON, facecolor=fond,
                            edgecolor="#333333", linewidth=1.6, zorder=3))
        ax.text(x, y, etat, ha="center", va="center", fontsize=15,
                fontweight="bold", color="#222222", zorder=4)


def dessiner():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 9.0))
    fig.subplots_adjust(left=.035, right=.965, bottom=.22, top=.86, wspace=.15)
    fig.suptitle("Robot nettoyeur : schéma du MDP", fontsize=20,
                 fontweight="bold", y=.972, color="#222222")
    fig.text(.5, .928, "Les étiquettes des flèches indiquent les probabilités de transition.",
             ha="center", fontsize=11, color="#444444")

    ax = axes[0]
    panneau(ax, "Action 0 : nettoyer", BLEU)
    fleche(ax, "LD", "LC", r"$(1-e)(1-\mathrm{eps})$", (0, 1.47), BLEU)
    fleche(ax, "LD", "O", r"$e$", (-.89, 2.32), BLEU)
    fleche(ax, "LC", "O", r"$e$", (.89, 2.32), BLEU)
    fleche(ax, "CD", "LD", r"$\mathrm{eps}$", (-1.34, .1), BLEU)
    fleche(ax, "CD", "LC", r"$1-\mathrm{eps}$", (-.32, .22), BLEU)
    fleche(ax, "CC", "LC", "1", (1.27, .1), BLEU)
    boucle(ax, "LD", "gauche", r"$(1-e)\,\mathrm{eps}$", (-1.65, 1.93), BLEU)
    boucle(ax, "LC", "droite", r"$1-e$", (1.65, 1.93), BLEU)
    boucle(ax, "O", "haut", "1", (0, 4.22), BLEU)

    ax = axes[1]
    panneau(ax, "Action 1 : charger", VERT)
    fleche(ax, "LD", "CD", "1", (-1.27, .1), VERT)
    fleche(ax, "LC", "CC", r"$1-\mathrm{pDust}$", (1.60, .1), VERT)
    fleche(ax, "LC", "CD", r"$\mathrm{pDust}$", (-.31, .23), VERT)
    fleche(ax, "CC", "CD", r"$\mathrm{pDust}$", (0, -.62), VERT)
    boucle(ax, "CD", "bas", "1", (-1, -1.98), VERT)
    boucle(ax, "CC", "bas", r"$1-\mathrm{pDust}$", (1, -1.98), VERT)
    boucle(ax, "O", "haut", "1", (0, 4.22), VERT)

    fig.text(.5, .175, "LD : salon sale     LC : salon propre     CD : chargeur, salon sale",
             ha="center", fontsize=11, color="#333333")
    fig.text(.5, .145, "CC : chargeur, salon propre     O : hors tension (état absorbant)",
             ha="center", fontsize=11, color="#333333")
    fig.text(.5, .102, r"$e$ : panne en nettoyant depuis le salon     eps : échec du nettoyage     pDust : poussière pendant la charge",
             ha="center", fontsize=10.5, color="#444444")
    fig.text(.5, .058, r"Récompenses d'état :   $r(LD)=r(CD)=rd$     $r(LC)=r(CC)=rc$     $r(O)=costcrash$",
             ha="center", fontsize=12, color="#222222")

    dossier = Path(__file__).resolve().parent
    fig.savefig(dossier / "schema_mdp.png", dpi=220, facecolor="white")
    fig.savefig(dossier / "schema_mdp.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    dessiner()
