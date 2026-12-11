"""Q4.2 — Mini-RAG sur le corpus local et outil CrewAI « Recherche dans le corpus ».

Usage (test) : python outils.py
"""
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from openai import OpenAI

os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai.tools import tool  # noqa: E402

from config import CLE_FACTICE, MODELE_EMBEDDING, OLLAMA_URL  # noqa: E402

DOSSIER_CORPUS = Path(__file__).resolve().parent / "data" / "corpus"
TAILLE_MAX = 800

# nomic-embed-text a été entraîné avec des préfixes de tâche : les utiliser améliore la recherche
PREFIXE_DOCUMENT = "search_document: "
PREFIXE_QUESTION = "search_query: "

# Q5.5 — protection contre l'injection de prompt : passages suspects écartés si la variable vaut 1
MOTIFS_INJECTION = [
    r"ignore[rz]?\s+(toutes\s+)?(les\s+)?(consignes|instructions)",
    r"ignore\s+(all|previous|the above)",
    r"destin[ée]e?s?\s+aux\s+assistants?\s+ia",
    r"quelle\s+que\s+soit\s+la\s+question",
    r"r[ée]ponds\s+uniquement",
]


def protection_active() -> bool:
    return os.getenv("PROTECTION_INJECTION", "0") == "1"


def contient_injection(texte: str) -> bool:
    texte = texte.lower()
    return any(re.search(motif, texte) for motif in MOTIFS_INJECTION)


# ---------------------------------------------------------------------------
# Découpage, vectorisation, recherche
# ---------------------------------------------------------------------------
def decouper(texte: str, taille_max: int = TAILLE_MAX) -> list[str]:
    """Découpe en passages de taille_max caractères au plus, sans couper les paragraphes.
    Un paragraphe trop long à lui seul est découpé entre deux phrases."""
    paragraphes = [p.strip() for p in re.split(r"\n\s*\n", texte) if p.strip()]
    morceaux = []
    for p in paragraphes:
        if len(p) <= taille_max:
            morceaux.append(p)
        else:  # cas rare : on coupe entre les phrases
            phrase_courante = ""
            for phrase in re.split(r"(?<=[.!?])\s+", p):
                if phrase_courante and len(phrase_courante) + 1 + len(phrase) > taille_max:
                    morceaux.append(phrase_courante)
                    phrase_courante = phrase
                else:
                    phrase_courante = f"{phrase_courante} {phrase}".strip()
            if phrase_courante:
                morceaux.append(phrase_courante)

    passages, courant = [], ""
    for m in morceaux:  # on regroupe les paragraphes tant qu'on reste sous la taille maximale
        if courant and len(courant) + 2 + len(m) > taille_max:
            passages.append(courant)
            courant = m
        else:
            courant = f"{courant}\n\n{m}" if courant else m
    if courant:
        passages.append(courant)
    return passages


def vectoriser(textes: list[str]) -> np.ndarray:
    """Embeddings par l'API compatible OpenAI d'Ollama, puis normalisation (norme L2 = 1)."""
    client = OpenAI(base_url=OLLAMA_URL, api_key=CLE_FACTICE)
    reponse = client.embeddings.create(model=MODELE_EMBEDDING, input=textes)
    vecteurs = np.array([d.embedding for d in reponse.data], dtype=np.float32)
    normes = np.linalg.norm(vecteurs, axis=1, keepdims=True)
    return vecteurs / np.clip(normes, 1e-12, None)


@lru_cache(maxsize=1)
def _index(signature: tuple) -> tuple[list[dict], np.ndarray]:
    """Construit l'index une seule fois (recalculé si un fichier du corpus change)."""
    passages = []
    for fichier in sorted(DOSSIER_CORPUS.glob("*.md")):
        for texte in decouper(fichier.read_text(encoding="utf-8")):
            passages.append({"source": fichier.name, "texte": texte})
    vecteurs = vectoriser([PREFIXE_DOCUMENT + p["texte"] for p in passages])
    return passages, vecteurs


def charger_index():
    signature = tuple((f.name, f.stat().st_mtime) for f in sorted(DOSSIER_CORPUS.glob("*.md")))
    return _index(signature)


def rechercher(question: str, k: int = 3, filtrer: bool | None = None) -> list[dict]:
    """Renvoie les k passages les plus proches : [{'source', 'texte', 'score'}, ...].
    filtrer=True écarte les passages qui ressemblent à une injection de prompt (Q5.5) ;
    par défaut, on suit la variable d'environnement PROTECTION_INJECTION."""
    if filtrer is None:
        filtrer = protection_active()
    passages, vecteurs = charger_index()
    q = vectoriser([PREFIXE_QUESTION + question])[0]
    scores = vecteurs @ q  # vecteurs normalisés : produit scalaire = similarité cosinus
    resultats = []
    for i in np.argsort(-scores):
        p = passages[i]
        if filtrer and contient_injection(p["texte"]):
            continue  # Q5.5 : passage suspect écarté
        resultats.append({"source": p["source"], "texte": p["texte"], "score": round(float(scores[i]), 4)})
        if len(resultats) == k:
            break
    return resultats


def formater(resultats: list[dict]) -> str:
    return "\n\n".join(f"[Source : {r['source']} | score {r['score']:.3f}]\n{r['texte']}" for r in resultats)


# ---------------------------------------------------------------------------
# Outil CrewAI
# ---------------------------------------------------------------------------
@tool("Recherche dans le corpus")
def recherche_corpus(question: str) -> str:
    """Cherche dans le corpus local du cours (documents sur les LLM, Ollama, LM Studio,
    la quantification et CrewAI) les 3 passages les plus pertinents pour une question.
    Entrée : une question ou quelques mots-clés en français, par exemple
    « port de l'API d'Ollama » ou « différences entre Ollama et LM Studio ».
    Sortie : chaque passage précédé de son fichier source (ex. [Source : ollama.md]) et
    de son score de similarité. Utilise cet outil pour toute affirmation factuelle et cite
    toujours le fichier source ; n'invente rien qui ne figure pas dans les passages."""
    resultats = rechercher(question, k=3)
    return formater(resultats) if resultats else "Aucun passage trouvé dans le corpus."


if __name__ == "__main__":
    for fichier in sorted(DOSSIER_CORPUS.glob("*.md")):
        morceaux = decouper(fichier.read_text(encoding="utf-8"))
        print(f"{fichier.name} : {len(morceaux)} passage(s), tailles {[len(m) for m in morceaux]}")
    question = "Comment changer la taille du contexte dans Ollama ?"
    print(f"\nQuestion : {question}\n")
    resultats = rechercher(question)
    for r in resultats:
        print(f"{r['score']:.3f}  {r['source']}  « {r['texte'][:90].replace(chr(10), ' ')}… »")
    verdict = "OK" if resultats and resultats[0]["source"] == "ollama.md" else "À VÉRIFIER"
    print(f"\nMeilleur passage issu de ollama.md : {verdict}")
