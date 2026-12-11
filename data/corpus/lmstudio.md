# LM Studio

LM Studio est une application de bureau avec interface graphique pour rechercher, télécharger et tester des modèles locaux. Elle s'appuie sur des moteurs d'inférence comme llama.cpp (format GGUF) et, sur les Mac Apple Silicon, MLX.

Depuis l'onglet Developer, ou avec la commande lms server start, LM Studio démarre un serveur local compatible OpenAI, par défaut sur le port 1234. L'outil en ligne de commande lms permet aussi de lister les modèles (lms ls), de les charger (lms load) et de voir ceux qui sont en mémoire (lms ps).

L'interface affiche pour chaque modèle les variantes de quantification disponibles et estime si elles tiennent dans la mémoire de la machine. On peut y régler la longueur de contexte, la part des couches déchargées sur le GPU et les paramètres d'échantillonnage.

LM Studio convient bien pour explorer et comparer des modèles de façon visuelle ; Ollama est souvent préféré pour l'automatisation, les scripts et les serveurs sans interface.
