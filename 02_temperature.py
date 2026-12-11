"""Q1.5 — Effet de la température et de la graine (seed) sur la diversité des réponses.

Usage : python 02_temperature.py            (serveur Ollama)
        python 02_temperature.py --lmstudio (serveur LM Studio)
Résultats détaillés : resultats/temperature.csv
"""
import csv
import importlib
import re
import sys
import unicodedata
from pathlib import Path

from config import LMSTUDIO_URL, MODELE_LMSTUDIO, MODELE_OLLAMA, OLLAMA_URL

# Le nom du module commence par un chiffre : on l'importe avec importlib
interroger = importlib.import_module("01_appel_api").interroger

QUESTION = "Propose un seul nom original pour la mascotte d'un club d'IA. Réponds par le nom uniquement."
NB_ESSAIS = 5
ESSAIS = [  # (libellé, température, graine)
    ("T = 0", 0.0, None),
    ("T = 0,7", 0.7, None),
    ("T = 1,5", 1.5, None),
    ("T = 1,5 + seed 42", 1.5, 42),
]


def normaliser(nom: str) -> str:
    """Rend comparables « Neuro ! », "neuro" et « Néuro » : minuscules, sans accents ni ponctuation."""
    nom = unicodedata.normalize("NFD", nom.strip().lower())
    nom = "".join(c for c in nom if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w\s-]", "", nom).strip()


if __name__ == "__main__":
    if "--lmstudio" in sys.argv:
        url, modele, serveur = LMSTUDIO_URL, MODELE_LMSTUDIO, "LM Studio"
    else:
        url, modele, serveur = OLLAMA_URL, MODELE_OLLAMA, "Ollama"
    print(f"Serveur : {serveur} — modèle : {modele}\n")

    Path("resultats").mkdir(exist_ok=True)
    synthese = []
    with open("resultats/temperature.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f, delimiter=";")
        ecrivain.writerow(["serveur", "essai", "temperature", "seed", "numero", "reponse"])
        for libelle, temperature, seed in ESSAIS:
            reponses = []
            for i in range(1, NB_ESSAIS + 1):
                texte, _, _ = interroger(url, modele, QUESTION, temperature=temperature, seed=seed)
                texte = texte.strip().splitlines()[0] if texte.strip() else ""
                reponses.append(texte)
                ecrivain.writerow([serveur, libelle, temperature, seed, i, texte])
            distinctes = len({normaliser(r) for r in reponses})
            synthese.append((libelle, distinctes))
            print(f"{libelle} : {distinctes} réponse(s) distincte(s) sur {NB_ESSAIS}")
            for r in reponses:
                print(f"   - {r}")
            print()

    print("Synthèse (à reporter dans le compte rendu)")
    print("| Essai | Réponses distinctes sur 5 |")
    print("|---|---|")
    for libelle, distinctes in synthese:
        print(f"| {libelle} | {distinctes} |")
