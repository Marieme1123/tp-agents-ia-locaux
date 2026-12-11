# Notions de base sur les LLM

Un grand modèle de langage (LLM) prédit le token suivant à partir des tokens précédents. Un token est un morceau de mot : en français, on compte en moyenne un peu plus d'un token par mot. Le coût et la vitesse d'un modèle se mesurent donc en tokens.

La fenêtre de contexte est le nombre maximal de tokens que le modèle peut prendre en compte en une fois : prompt système, historique, documents fournis et réponse générée. Si le contexte est dépassé, les tokens les plus anciens sont tronqués et le modèle « oublie » une partie de la consigne.

La température règle le caractère aléatoire du tirage du token suivant. À 0, le modèle choisit presque toujours le token le plus probable : les réponses sont stables et reproductibles. Au-dessus de 1, les réponses deviennent plus variées mais aussi plus souvent incohérentes. Le paramètre top_p limite le tirage aux tokens les plus probables dont la probabilité cumulée atteint p. La graine (seed) rend un tirage aléatoire reproductible.

Une hallucination est une affirmation fausse présentée avec assurance. Le RAG (génération augmentée par la recherche) réduit ce risque : on recherche d'abord des passages pertinents dans une base documentaire, puis on demande au modèle de répondre à partir de ces passages, en citant ses sources.
