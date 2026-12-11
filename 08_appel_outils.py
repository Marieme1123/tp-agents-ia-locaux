"""Partie 7, exercice 2 — Appel d'outils (function calling) sans framework.

Usage : python 08_appel_outils.py             # Ollama
        python 08_appel_outils.py --lmstudio  # LM Studio
"""
import json
import sys

from openai import OpenAI

from config import CLE_FACTICE, LMSTUDIO_URL, MODELE_LMSTUDIO, MODELE_OLLAMA, OLLAMA_URL

QUESTION = ("Combien de mémoire faut-il pour les poids d'un modèle de 70 milliards de paramètres en 16 bits "
            "et en 4 bits ? La version 4 bits tient-elle sur une carte graphique de 24 Go ?")


# ---------------------------------------------------------------------------
# Les outils : de simples fonctions Python
# ---------------------------------------------------------------------------
def memoire_modele(parametres_milliards: float, bits: int) -> dict:
    """Taille des poids en Go : paramètres × bits / 8 (1 Go = 10^9 octets)."""
    return {"parametres_milliards": parametres_milliards, "bits": bits,
            "taille_go": round(parametres_milliards * bits / 8, 2)}


def tient_en_memoire(besoin_go: float, memoire_go: float) -> dict:
    """Ajoute une marge de 20 % (cache KV, activations, surcoût du moteur) et compare."""
    besoin_avec_marge = round(besoin_go * 1.2, 2)
    return {"besoin_go": besoin_go, "besoin_avec_marge_go": besoin_avec_marge,
            "memoire_go": memoire_go, "tient": besoin_avec_marge <= memoire_go}


FONCTIONS = {"memoire_modele": memoire_modele, "tient_en_memoire": tient_en_memoire}

OUTILS = [
    {"type": "function", "function": {
        "name": "memoire_modele",
        "description": "Calcule la taille en Go des poids d'un modèle à partir de son nombre de paramètres "
                       "(en milliards) et du nombre de bits par poids.",
        "parameters": {"type": "object", "properties": {
            "parametres_milliards": {"type": "number", "description": "Nombre de paramètres en milliards, ex. 70"},
            "bits": {"type": "integer", "description": "Bits par poids : 16, 8 ou 4"}},
            "required": ["parametres_milliards", "bits"]}}},
    {"type": "function", "function": {
        "name": "tient_en_memoire",
        "description": "Indique si un besoin mémoire (en Go) tient dans une mémoire disponible (en Go), "
                       "avec une marge de sécurité de 20 %.",
        "parameters": {"type": "object", "properties": {
            "besoin_go": {"type": "number", "description": "Mémoire nécessaire en Go"},
            "memoire_go": {"type": "number", "description": "Mémoire disponible en Go, ex. 24"}},
            "required": ["besoin_go", "memoire_go"]}}},
]


def executer(appel) -> str:
    """Exécute un appel d'outil de façon sûre : outil inconnu ou arguments invalides
    → message d'erreur renvoyé au modèle (jamais d'eval/exec, jamais de plantage)."""
    nom = appel.function.name
    if nom not in FONCTIONS:
        return json.dumps({"erreur": f"Outil inconnu : {nom}. Outils disponibles : {list(FONCTIONS)}"})
    try:
        arguments = json.loads(appel.function.arguments or "{}")
        if not isinstance(arguments, dict):
            raise ValueError("les arguments doivent être un objet JSON")
        schema = next(o["function"]["parameters"] for o in OUTILS if o["function"]["name"] == nom)
        manquants = [a for a in schema["required"] if a not in arguments]
        inconnus = [a for a in arguments if a not in schema["properties"]]
        if manquants or inconnus:
            raise ValueError(f"arguments manquants {manquants}, inconnus {inconnus}")
        valeurs = {k: float(v) for k, v in arguments.items()}  # refuse les valeurs non numériques
        if nom == "memoire_modele":
            valeurs["bits"] = int(valeurs["bits"])
        return json.dumps(FONCTIONS[nom](**valeurs), ensure_ascii=False)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        return json.dumps({"erreur": f"Arguments invalides pour {nom} : {e}"}, ensure_ascii=False)


def agent(question, url, modele, max_tours=6):
    """Boucle : tant que le modèle demande des outils, on les exécute et on lui renvoie les résultats."""
    client = OpenAI(base_url=url, api_key=CLE_FACTICE)
    messages = [
        {"role": "system", "content": "Tu es un assistant technique. Utilise les outils pour tout calcul, "
                                      "puis réponds en français en reprenant exactement leurs résultats."},
        {"role": "user", "content": question},
    ]
    nb_appels = 0
    for tour in range(1, max_tours + 1):
        reponse = client.chat.completions.create(model=modele, messages=messages, tools=OUTILS, temperature=0)
        message = reponse.choices[0].message
        if not message.tool_calls:
            return {"reponse": message.content, "tours": tour, "appels_outils": nb_appels}
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [c.model_dump() for c in message.tool_calls]})
        for appel in message.tool_calls:
            nb_appels += 1
            resultat = executer(appel)
            print(f"  [tour {tour}] {appel.function.name}({appel.function.arguments}) → {resultat}")
            messages.append({"role": "tool", "tool_call_id": appel.id, "content": resultat})
    return {"reponse": "Arrêt : nombre maximal de tours atteint.", "tours": max_tours, "appels_outils": nb_appels}


if __name__ == "__main__":
    if "--lmstudio" in sys.argv:
        url, modele, serveur = LMSTUDIO_URL, MODELE_LMSTUDIO, "LM Studio"
    else:
        url, modele, serveur = OLLAMA_URL, MODELE_OLLAMA, "Ollama"
    print(f"Serveur : {serveur} — modèle : {modele}\nQuestion : {QUESTION}\n")
    r = agent(QUESTION, url, modele)
    print(f"\nRéponse finale : {r['reponse']}")
    print(f"Tours : {r['tours']} | Appels d'outils : {r['appels_outils']}")
    print("Valeurs exactes attendues : 140 Go en 16 bits ; 35 Go en 4 bits ; 35 × 1,2 = 42 Go > 24 Go → ne tient pas.")
