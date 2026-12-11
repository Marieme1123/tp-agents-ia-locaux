"""Configuration commune du TP : adresses des serveurs locaux et noms des modèles.
Adaptez les noms de modèles à ceux réellement installés sur votre machine
(commande `ollama list` pour Ollama, `lms ls` ou l'onglet « My Models » pour LM Studio).
"""
import os

# Ollama expose une API compatible OpenAI sous /v1
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
MODELE_OLLAMA = os.getenv("MODELE_OLLAMA", "qwen2.5:7b")
MODELE_EMBEDDING = os.getenv("MODELE_EMBEDDING", "nomic-embed-text")

# LM Studio : serveur local démarré depuis l'onglet Developer ou avec `lms server start`
LMSTUDIO_URL = os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1")
MODELE_LMSTUDIO = os.getenv("MODELE_LMSTUDIO", "qwen2.5-7b-instruct-1m")

# Les deux serveurs ignorent la clé, mais le client OpenAI exige une valeur
CLE_FACTICE = "local"
