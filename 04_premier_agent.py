"""Q3.3 à Q3.6 — Premier agent CrewAI : un vulgarisateur en intelligence artificielle.

Usage :
  python 04_premier_agent.py                         # Ollama, notion par défaut
  python 04_premier_agent.py "la température"        # autre notion
  python 04_premier_agent.py --baclee                # Q3.5 : backstory « Tu réponds vite, sans vérifier. »
  python 04_premier_agent.py --lmstudio              # Q3.6 : même agent servi par LM Studio
  python 04_premier_agent.py --prompt                # Q3.4 : affiche le prompt exact assemblé par CrewAI
"""
import sys
import time

from llms import llm_lmstudio, llm_ollama  # importe aussi la désactivation de la télémétrie

from crewai import Agent, Crew, Process, Task  # noqa: E402
from crewai.events import LLMCallStartedEvent, crewai_event_bus  # noqa: E402


def afficher_prompt(source, event):
    """Q3.4 — affiche les messages réellement envoyés au modèle par CrewAI."""
    print("\n================ PROMPT ASSEMBLÉ PAR CREWAI ================")
    messages = event.messages if isinstance(event.messages, list) else [{"role": "user", "content": event.messages}]
    for m in messages:
        role = m.get("role", "?") if isinstance(m, dict) else "?"
        contenu = m.get("content", "") if isinstance(m, dict) else str(m)
        print(f"--- [{role}] ({len(str(contenu))} caractères) ---\n{contenu}\n")
    print("============================================================\n")

BACKSTORY_INITIALE = (
    "Tu es enseignant en intelligence artificielle depuis quinze ans. Tu expliques les notions "
    "techniques à des étudiants débutants avec des mots simples, des analogies de la vie courante "
    "et des exemples chiffrés exacts. Tu vérifies chaque affirmation et tu signales les limites."
)
BACKSTORY_BACLEE = "Tu réponds vite, sans vérifier."

if __name__ == "__main__":
    options = [a for a in sys.argv[1:] if a.startswith("--")]
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    notion = arguments[0] if arguments else "la quantification d'un modèle"
    if "--prompt" in options:
        crewai_event_bus.on(LLMCallStartedEvent)(afficher_prompt)

    # Q3.6 : seule la ligne qui choisit le LLM change
    llm = llm_lmstudio(temperature=0.3) if "--lmstudio" in options else llm_ollama(temperature=0.3)

    vulgarisateur = Agent(
        role="Vulgarisateur en intelligence artificielle",
        goal="Expliquer une notion d'IA de façon juste, claire et accessible à un étudiant débutant",
        backstory=BACKSTORY_BACLEE if "--baclee" in options else BACKSTORY_INITIALE,
        llm=llm,
        allow_delegation=False,
        verbose=True,  # Q3.4 : affiche la trace (prompt assemblé, réponse)
    )

    explication = Task(
        description=(
            "Explique la notion suivante : {notion}.\n"
            "Écris exactement quatre paragraphes, dans cet ordre : "
            "1) une définition ; 2) une analogie de la vie courante ; "
            "3) un exemple chiffré ; 4) une limite ou un point de vigilance."
        ),
        expected_output=(
            "Un texte en français de 150 à 250 mots, en quatre paragraphes : "
            "définition, analogie, exemple chiffré, limite."
        ),
        agent=vulgarisateur,
    )

    equipe = Crew(agents=[vulgarisateur], tasks=[explication], process=Process.sequential, verbose=True)

    debut = time.perf_counter()
    resultat = equipe.kickoff(inputs={"notion": notion})
    duree = time.perf_counter() - debut

    print("\n================ RÉSULTAT ================")
    print(resultat.raw)
    print("==========================================")
    print(f"Serveur : {'LM Studio' if '--lmstudio' in options else 'Ollama'} | modèle : {llm.model}")
    print(f"Backstory : {'bâclée' if '--baclee' in options else 'initiale'}")
    print(f"Nombre de mots : {len(resultat.raw.split())} | Durée : {duree:.1f} s")
    print("Tokens :", resultat.token_usage)