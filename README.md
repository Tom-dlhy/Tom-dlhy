# Tom Delahaye

**Data & AI Engineer | IA Générative, Systèmes Agentiques, Machine Learning & Cloud**

Ingénieur spécialisé en **Data Science et Intelligence Artificielle**, diplômé de l'ESILV avec un double diplôme en Management à l'EMLV.

Je conçois des solutions d'IA allant de l'expérimentation jusqu'à la mise en œuvre d'applications complètes : modèles de Machine Learning, pipelines RAG, architectures multi-agents, APIs, traitements de données et applications déployées dans le cloud.

Je m'intéresse particulièrement à l'**IA générative, aux systèmes agentiques et à l'AI Engineering**, avec une attention particulière portée à la conception de solutions fiables répondant à des problématiques métier concrètes.

---

## Expériences

### Data Science & IA Générative — AVISIA / AAA DATA

Travail sur différents projets de Data Science et d'IA générative appliqués au secteur de la donnée automobile.

Principaux sujets :

* refonte de modèles de scoring prédictif avec **LightGBM, Optuna et Snowflake ML** ;
* conception et évaluation de pipelines de Machine Learning avec validation temporelle et métriques de ranking ;
* développement de workflows d'IA générative avec **AWS Bedrock** ;
* automatisation de processus de génération et d'analyse de documents métier ;
* développement d'applications Data/IA avec **FastAPI, React et TypeScript** ;
* étude de la valeur opérationnelle des systèmes d'IA générative selon plusieurs dimensions : fiabilité, adoption, effort humain et scalabilité.

### AI Engineer — SIPLEC / E.Leclerc

Conception de solutions d'IA et d'automatisation destinées à différents besoins métier internes.

Principaux projets :

* développement d'un assistant documentaire combinant ingestion, recherche vectorielle, RAG et backend agentique ;
* conception d'un agent IA pour l'analyse de dossiers d'appels d'offres ;
* développement d'APIs pour l'enrichissement et la standardisation de workflows Jira ;
* automatisation de contrôles de qualité des données.

Cette expérience m'a notamment permis de travailler sur le **NLP, le traitement de documents multi-formats, les embeddings, le RAG, ADK, MCP, FastAPI, React, Cloud Run et Cloud SQL**.

---

## Projets

### Pixia — Assistant d'apprentissage multi-agents

[Backend](https://github.com/Tom-dlhy/Pixia-Backend) · [Frontend](https://github.com/Tom-dlhy/Pixia-Frontend)

Plateforme éducative multi-agents développée dans le cadre du **Google Cloud GCPU AI for Impact Hackathon**, dont le projet a atteint la finale.

Pixia repose sur un orchestrateur central coordonnant plusieurs agents spécialisés capables de générer des cours, exercices, évaluations et parcours pédagogiques complets.

La plateforme combine sorties LLM structurées, gestion persistante des sessions, copilotes contextuels, traitement de documents et intégration d'outils externes via MCP.

**Technologies :** Python, FastAPI, Google ADK, Gemini, MCP, PostgreSQL, SQLAlchemy, React, TypeScript, TanStack, Cloud SQL, Cloud Run

---

### Local LLM Consensus Engine

[GitHub](https://github.com/Tom-dlhy/local-llm-consensus-engine)

Système d'IA distribué permettant à plusieurs LLM exécutés localement de répondre indépendamment à une même question, d'évaluer leurs réponses respectives puis de contribuer à une synthèse finale produite par un modèle Chairman.

L'application supporte une exécution locale ou distribuée grâce à une architecture **Master/Worker**, permettant notamment de déporter l'inférence des modèles sur une machine dédiée via Ollama.

**Technologies :** Python, FastAPI, Ollama, Pydantic, HTTPX, React, TypeScript, TanStack, Vite

---

### Higgs Boson Hybrid Learning

[GitHub](https://github.com/Tom-dlhy/higgs-boson-hybrid-learning)

Projet de Machine Learning avancé combinant **programmation génétique, Active Learning et Ensemble Learning** pour la classification de signaux liés au boson de Higgs.

Le projet explore différentes stratégies de sélection d'échantillons basées sur l'incertitude et la diversité, des classifieurs évolutionnaires ainsi que plusieurs méthodes de vote, tout en comparant les performances et le coût computationnel des différentes approches.

**Technologies :** Python, DEAP, Scikit-learn, NumPy, Pandas, Active Learning, K-Means, Ensemble Learning

---

### Advanced Document RAG Chatbot

[GitHub](https://github.com/Tom-dlhy/ChatBot-Project)

Assistant documentaire capable d'ingérer plusieurs formats de fichiers, d'en extraire et segmenter le contenu, puis d'identifier les passages sémantiquement pertinents afin de générer des réponses contextualisées.

Le pipeline combine traitement documentaire, embeddings, recherche vectorielle et mémoire conversationnelle dans une architecture **Retrieval-Augmented Generation**.

**Technologies :** Python, LangChain, OpenAI, GPT-4o, ChromaDB, PyMuPDF, EasyOCR, Pandas, NumPy

---

### Fraud Detection System

[GitHub](https://github.com/Tom-dlhy/Fraud-Detection-in-Digital-Transactions)

Pipeline de Machine Learning et Deep Learning développé sur un dataset comprenant **1 million de transactions numériques**.

Le projet compare différentes approches de classification : modèles classiques, arbres boostés, stacking et réseaux de neurones. Une attention particulière est portée au déséquilibre des classes, à l'optimisation des hyperparamètres et à l'évaluation orientée vers la détection des fraudes.

La meilleure architecture testée atteint un **F2-score d'environ 0,9998 sur le dataset du projet**.

**Technologies :** Python, Scikit-learn, XGBoost, TensorFlow, Keras, Optuna, SMOTE, Pandas, NumPy

---

### Movie Recommendation System

[GitHub](https://github.com/Tom-dlhy/Movie-Recommendation-System)

Moteur de recommandation basé sur le **Collaborative Filtering**, développé à partir du dataset MovieLens 100K contenant 100 000 évaluations de films.

Le projet compare différentes stratégies d'imputation des notes manquantes avant d'utiliser la **Singular Value Decomposition (SVD)** afin d'apprendre des représentations latentes des utilisateurs et des films et de produire des recommandations personnalisées.

**Technologies :** Python, Pandas, NumPy, Scikit-learn, KNN, SVD, Collaborative Filtering

---

### Biscuit Optimization

[GitHub](https://github.com/Tom-dlhy/Biscuit-Optimization)

Projet d'optimisation combinatoire visant à maximiser la rentabilité d'une chaîne de production en déterminant le placement optimal de différents biscuits sur une bande de pâte contenant plusieurs types de défauts.

Différentes méthodes sont implémentées et comparées : **algorithmes génétiques, heuristiques gloutonnes, programmation par contraintes et programmation dynamique**.

**Technologies :** Python, Google OR-Tools, NumPy, Genetic Algorithms, CSP, Dynamic Programming, Greedy Search

---

## Compétences techniques

### Intelligence Artificielle & IA Générative

`LLMs` `RAG` `Agentic AI` `Multi-Agent Systems` `Google ADK` `MCP` `AWS Bedrock` `Gemini` `OpenAI` `Ollama`

### Machine Learning

`Scikit-learn` `LightGBM` `XGBoost` `Optuna` `SHAP` `TensorFlow` `PyTorch` `Ensemble Learning` `Active Learning`

### Backend & Data

`Python` `FastAPI` `SQL` `PostgreSQL` `Snowflake` `Pandas` `NumPy` `SQLAlchemy`

### Frontend

`React` `TypeScript` `TanStack` `Vite` `Tailwind CSS`

### Cloud & Engineering

`Google Cloud` `Cloud Run` `Cloud SQL` `AWS` `Docker` `Git` `GitHub`

---

## Domaines d'intérêt

Je m'intéresse particulièrement à :

* l'IA générative et aux applications basées sur les LLMs ;
* aux architectures agentiques et multi-agents ;
* au Retrieval-Augmented Generation ;
* au Machine Learning et à l'évaluation de modèles ;
* à l'automatisation de workflows par l'IA ;
* au développement backend pour les applications d'IA ;
* au déploiement cloud et à l'industrialisation de systèmes d'IA.

---

## Contact

**LinkedIn :** [linkedin.com/in/tom-delahaye4](https://www.linkedin.com/in/tom-delahaye4/)
**GitHub :** [github.com/Tom-dlhy](https://github.com/Tom-dlhy)
**Email :** [delahaye.tom@icloud.com](mailto:delahaye.tom@icloud.com)
