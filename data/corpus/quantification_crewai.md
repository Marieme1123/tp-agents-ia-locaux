# Quantification et CrewAI

La quantification réduit la précision des poids d'un modèle, par exemple de 16 bits à 4 bits par poids. Un modèle de 7 milliards de paramètres occupe environ 14 Go en 16 bits, mais seulement 4 à 5 Go en 4 bits. La qualité baisse un peu, surtout en dessous de 4 bits. Dans le format GGUF, le suffixe Q4_K_M désigne une quantification sur 4 bits de type « K-quant », taille moyenne, souvent considérée comme un bon compromis.

CrewAI est un framework Python pour orchestrer plusieurs agents. Un agent est défini par un rôle (role), un objectif (goal), un contexte narratif (backstory), un LLM et éventuellement des outils. Une tâche (Task) décrit le travail à faire (description) et le résultat attendu (expected_output). Une équipe (Crew) réunit agents et tâches et les exécute selon un processus : séquentiel, où les tâches s'enchaînent dans l'ordre, ou hiérarchique, où un agent manager répartit le travail.

Le paramètre context d'une tâche transmet les résultats d'autres tâches. Le paramètre output_pydantic impose un format de sortie validé par un modèle Pydantic. Un garde-fou (guardrail) est une fonction qui valide la sortie d'une tâche et demande une nouvelle tentative si elle ne convient pas.
