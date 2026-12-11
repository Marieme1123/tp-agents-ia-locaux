"""Q3.2 — Fabriques de LLM pour CrewAI (Ollama et LM Studio)."""
import os

# Désactive la télémétrie et la question interactive « View trace? » de CrewAI (annexe E)
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import LLM  # noqa: E402

from config import CLE_FACTICE, LMSTUDIO_URL, MODELE_LMSTUDIO, MODELE_OLLAMA, OLLAMA_URL  # noqa: E402


def llm_ollama(temperature: float = 0.2) -> LLM:
    """LLM servi par Ollama : CrewAI 1.x reconnaît nativement le préfixe « ollama/ »."""
    return LLM(model=f"ollama/{MODELE_OLLAMA}", base_url=OLLAMA_URL, temperature=temperature)


def llm_lmstudio(temperature: float = 0.2) -> LLM:
    """LLM servi par LM Studio : pas de préfixe natif, on passe par le fournisseur
    « openai/ » (API compatible OpenAI) en changeant l'adresse et avec une clé factice."""
    return LLM(model=f"openai/{MODELE_LMSTUDIO}", base_url=LMSTUDIO_URL,
               api_key=CLE_FACTICE, temperature=temperature)


if __name__ == "__main__":
    print("Ollama   :", llm_ollama().model, "→", OLLAMA_URL)
    print("LM Studio:", llm_lmstudio().model, "→", LMSTUDIO_URL)
