"""Q2.6 — Mesure du débit de LM Studio pour la configuration actuellement chargée.

Usage : charger d'abord le modèle avec les réglages voulus, par exemple
    lms load qwen2.5-7b-instruct-1m --context-length 4096 --gpu off
puis lancer :
    python mesure_q26.py "contexte 4096, GPU off"
Le résultat est ajouté à resultats/mesures_q26.csv.
"""
import csv
import importlib
import sys
from pathlib import Path

from config import LMSTUDIO_URL, MODELE_LMSTUDIO

interroger = importlib.import_module("01_appel_api").interroger

QUESTION = "Explique la quantification d'un modèle de langage en trois phrases."
ESSAIS = 2  # le 1er appel peut inclure un temps de préchauffage : on garde aussi le 2e

if __name__ == "__main__":
    configuration = sys.argv[1] if len(sys.argv) > 1 else "configuration non précisée"
    debits = []
    for i in range(1, ESSAIS + 1):
        _, duree, tokens = interroger(LMSTUDIO_URL, MODELE_LMSTUDIO, QUESTION, temperature=0)
        debit = tokens / duree if duree > 0 else 0
        debits.append(debit)
        print(f"Essai {i} : {tokens} tokens en {duree:.1f} s → {debit:.2f} tokens/s")
    print(f"Configuration « {configuration} » : débit du 2e essai = {debits[-1]:.2f} tokens/s")

    fichier = Path("resultats/mesures_q26.csv")
    fichier.parent.mkdir(exist_ok=True)
    nouveau = not fichier.exists()
    with fichier.open("a", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f, delimiter=";")
        if nouveau:
            ecrivain.writerow(["configuration", "debit_essai_1", "debit_essai_2"])
        ecrivain.writerow([configuration] + [f"{d:.2f}" for d in debits])
    print(f"Ajouté à {fichier}")