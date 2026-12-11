# Ollama

Ollama est un outil open source en ligne de commande qui télécharge et exécute des modèles localement. La commande ollama pull télécharge un modèle, ollama run ouvre une conversation, ollama list affiche les modèles installés et ollama ps les modèles chargés en mémoire.

Ollama tourne comme un service en arrière-plan et expose une API sur le port 11434. Il propose une API native (/api/chat, /api/generate) et une API compatible OpenAI sous /v1, ce qui permet d'utiliser le client OpenAI ou CrewAI sans changer de code.

Un Modelfile permet de créer un modèle personnalisé à partir d'un modèle existant : instruction FROM pour le modèle de base, PARAMETER pour la température ou la taille du contexte (num_ctx), SYSTEM pour le prompt système. On le construit avec ollama create nom -f Modelfile.

La taille de contexte par défaut d'Ollama est modeste ; pour travailler sur de longs documents, il faut augmenter num_ctx, au prix d'une consommation de mémoire plus élevée. Ollama sait aussi produire des sorties structurées : on passe un schéma JSON dans le champ format et le décodage est contraint pour respecter ce schéma.
