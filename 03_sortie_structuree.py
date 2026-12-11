"""Q2.4 et Q2.5 — Sortie structurée avec Pydantic et la bibliothèque ollama.

Usage : python 03_sortie_structuree.py
  1. Q2.4 : extraction avec décodage contraint (format=schéma JSON) sur un texte complet
     puis sur un texte où des informations manquent.
  2. Q2.5 : 5 exécutions AVEC format et 5 exécutions SANS format (consigne « réponds en JSON »
     dans le prompt seulement), et comptage des sorties qui passent la validation Pydantic.
"""
import json
import re
import traceback
from pathlib import Path
from typing import Optional

from ollama import Client
from pydantic import BaseModel, Field, ValidationError

from config import MODELE_OLLAMA, OLLAMA_URL

# La bibliothèque ollama utilise l'API native (/api/chat) : on retire le suffixe /v1
client = Client(host=OLLAMA_URL.removesuffix("/v1"))


class FicheModele(BaseModel):
    nom: str = Field(description="Nom du modèle")
    editeur: Optional[str] = Field(description="Entreprise ou organisation qui publie le modèle, null si absent")
    parametres_milliards: Optional[float] = Field(description="Nombre de paramètres en milliards, null si absent")
    fenetre_contexte: Optional[int] = Field(description="Fenêtre de contexte en tokens, null si absente")
    quantification: Optional[str] = Field(description="Quantification (ex. Q4_K_M), null si absente")
    usages: list[str] = Field(description="Usages cités dans le texte")


TEXTE_COMPLET = (
    "Qwen2.5 7B Instruct est un modèle de langage publié par Alibaba Cloud. Il compte environ "
    "7,6 milliards de paramètres et accepte une fenêtre de contexte de 32 768 tokens. La version "
    "installée sur le poste est quantifiée en Q4_K_M. On l'utilise pour la conversation, le résumé "
    "de documents et l'appel d'outils."
)
TEXTE_INCOMPLET = (  # ni fenêtre de contexte, ni quantification
    "Llama 3.2 3B est un petit modèle de Meta, conçu pour tourner sur un ordinateur portable. "
    "Il est utile pour classer des textes et rédiger des résumés courts."
)

CONSIGNE = ("Extrais du texte suivant les informations sur le modèle : nom, editeur, "
            "parametres_milliards, fenetre_contexte, quantification, usages. "
            "Si une information est absente du texte, mets null : n'invente rien.\n\nTexte : ")


def extraire(texte: str, contraint: bool = True, temperature: float = 0) -> str:
    """Renvoie la réponse brute du modèle (texte JSON attendu)."""
    if contraint:
        reponse = client.chat(
            model=MODELE_OLLAMA,
            messages=[{"role": "user", "content": CONSIGNE + texte}],
            format=FicheModele.model_json_schema(),  # décodage contraint par le schéma
            options={"temperature": temperature},
        )
    else:
        reponse = client.chat(
            model=MODELE_OLLAMA,
            messages=[{"role": "user", "content": CONSIGNE + texte + "\n\nRéponds en JSON."}],
            options={"temperature": temperature},
        )
    return reponse.message.content


def apercu(brut: str, n: int = 90) -> str:
    """Version affichable : les caractères de contrôle (\\r, \\x1a…) sont remplacés par des espaces,
    car la console Windows les interprète et peut couper l'affichage."""
    return "".join(c if c.isprintable() else " " for c in brut.strip())[:n]


def valider(brut: str):
    """Validation stricte : le texte doit être exactement un JSON conforme au schéma."""
    try:
        return FicheModele.model_validate_json(brut), None
    except ValidationError as e:
        return None, f"{e.error_count()} erreur(s) : {e.errors()[0]['msg']}"


def valider_apres_nettoyage(brut: str) -> bool:
    """Validation tolérante : on retire les balises ```json``` et le texte autour du JSON."""
    trouve = re.search(r"\{.*\}", brut, re.DOTALL)
    if not trouve:
        return False
    try:
        FicheModele.model_validate(json.loads(trouve.group(0)))
        return True
    except (json.JSONDecodeError, ValidationError):
        return False


if __name__ == "__main__":
    print(f"Modèle : {MODELE_OLLAMA}\n")
    print("=== Q2.4 — Décodage contraint par le schéma Pydantic ===")
    for titre, texte in [("Texte complet", TEXTE_COMPLET), ("Texte incomplet", TEXTE_INCOMPLET)]:
        brut = extraire(texte, contraint=True)
        fiche, erreur = valider(brut)
        print(f"\n--- {titre} ---")
        if fiche:
            print(fiche.model_dump_json(indent=2))
        else:
            print("Échec de validation :", erreur, "\nSortie brute :", brut)

    print("\n=== Q2.5 — Avec ou sans le paramètre format (5 exécutions chacun) ===")
    Path("resultats").mkdir(exist_ok=True)
    journal = Path("resultats/sortie_structuree_brute.txt")
    with journal.open("w", encoding="utf-8") as f:
        for contraint in (True, False):
            mode = "AVEC format (décodage contraint)" if contraint else "SANS format (« réponds en JSON »)"
            strictes, tolerantes = 0, 0
            print(f"\n--- {mode} ---", flush=True)
            for i in range(1, 6):
                print(f"  {i}. génération en cours…", flush=True)
                try:
                    brut = extraire(TEXTE_COMPLET, contraint=contraint)
                except Exception:
                    print("     ERREUR pendant l'appel au modèle :")
                    traceback.print_exc()
                    continue
                f.write(f"===== {mode} — essai {i} =====\n{brut}\n\n")
                f.flush()
                fiche, erreur = valider(brut)
                ok_tolerant = valider_apres_nettoyage(brut)
                strictes += fiche is not None
                tolerantes += ok_tolerant
                print(f"     validation stricte : {'OK ' if fiche else 'NON'} | après nettoyage : "
                      f"{'OK ' if ok_tolerant else 'NON'} | {apercu(brut)}…", flush=True)
                if erreur:
                    print(f"     raison : {apercu(erreur, 120)}", flush=True)
            print(f"  → {strictes}/5 valides (strict), {tolerantes}/5 valides après nettoyage", flush=True)
    print(f"\nRéponses brutes enregistrées dans {journal}")
    print("Fin du script.")