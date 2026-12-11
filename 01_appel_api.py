"""Q1.3 — Interroger Ollama et LM Studio par leur API compatible OpenAI.

Usage : python 01_appel_api.py
Chaque lancement ajoute une ligne par serveur dans resultats/mesures_appel_api.csv (utile pour Q1.4).
"""
import csv
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from config import CLE_FACTICE, LMSTUDIO_URL, MODELE_LMSTUDIO, MODELE_OLLAMA, OLLAMA_URL

MESSAGE_SYSTEME = "Réponds en français, en trois phrases maximum."
QUESTION = "Qu'est-ce qu'une fenêtre de contexte dans un grand modèle de langage ?"


def interroger(url, modele, question, temperature=0.2, seed=None):
    """Envoie la question au serveur et renvoie (texte, durée en s, tokens générés)."""
    client = OpenAI(base_url=url, api_key=CLE_FACTICE)  # la clé est ignorée mais obligatoire
    parametres = {}
    if seed is not None:
        parametres["seed"] = seed
    debut = time.perf_counter()
    reponse = client.chat.completions.create(
        model=modele,
        messages=[
            {"role": "system", "content": MESSAGE_SYSTEME},
            {"role": "user", "content": question},
        ],
        temperature=temperature,
        **parametres,
    )
    duree = time.perf_counter() - debut
    texte = reponse.choices[0].message.content or ""
    tokens = reponse.usage.completion_tokens if reponse.usage else 0
    return texte, duree, tokens


if __name__ == "__main__":
    serveurs = {
        "Ollama": (OLLAMA_URL, MODELE_OLLAMA),
        "LM Studio": (LMSTUDIO_URL, MODELE_LMSTUDIO),
    }
    fichier = Path("resultats/mesures_appel_api.csv")
    fichier.parent.mkdir(exist_ok=True)
    nouveau = not fichier.exists()

    with fichier.open("a", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f, delimiter=";")
        if nouveau:
            ecrivain.writerow(["horodatage", "serveur", "modele", "duree_s", "tokens", "debit_tok_s"])
        for nom, (url, modele) in serveurs.items():
            try:
                texte, duree, tokens = interroger(url, modele, QUESTION)
            except Exception as e:
                print(f"--- {nom} : ERREUR → {e}\n")
                continue
            debit = tokens / duree if duree > 0 else 0
            print(f"--- {nom} ({modele}) ---")
            print(texte.strip())
            print(f"Durée : {duree:.1f} s | Tokens générés : {tokens} | Débit : {debit:.1f} tokens/s\n")
            ecrivain.writerow([datetime.now().isoformat(timespec="seconds"), nom, modele,
                               f"{duree:.2f}", tokens, f"{debit:.2f}"])
    print(f"Mesures ajoutées à {fichier}")
