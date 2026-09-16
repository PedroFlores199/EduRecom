# EduRecom — Hybrid online course recommender

Recommender system for a course platform: it groups users by behavior, looks for the
most similar ones inside each group, and combines what they did with the user's own
interests to suggest their next courses. It is served over a REST API and has a
minimal interface for trying it out.

Project from the **Specialization Course in Artificial Intelligence and Big Data**
(Machine Learning Systems module).

## How it recommends

```mermaid
flowchart LR
    E["events.csv<br/>(sessions, progress, rating)"] --> F["Per-user features<br/>+ topic affinity"]
    F --> K["KMeans<br/>k chosen by silhouette"]
    F --> S["Cosine similarity<br/>between users"]
    K --> N["Neighbors: the 15 most<br/>similar in the same cluster"]
    S --> N
    N --> H["Hybrid score"]
    T["Topic affinity"] --> H
    P["Popularity"] --> H
    H --> R["Top 5 courses<br/>not taken yet"]
```

The score of each candidate course is a mix of three signals:

| Signal | Weight | What it measures |
|---|---|---|
| Collaborative filtering | 0.55 | How many neighbors (weighted by similarity) took that course |
| Topic affinity | 0.35 | The user's average progress in the course's topic |
| Popularity | 0.10 | How many distinct users took it |

Courses the user has already taken are left out.

## Technical decisions

- **The number of clusters is not set by hand.** It tries 2 to 6 and keeps the one with
  the best *silhouette*. With the demo data it usually comes out as 3.
- **Neighbors only within the cluster.** Cosine similarity is computed across everyone, but
  neighbors are looked for only inside the user's own group: it keeps a "Datos e IA" profile from
  getting recommendations from someone in "Negocio" just because they share one course.
- **Clusters have names.** They are named after their two dominant topics
  (*Datos e IA*, *Cloud y Web*, *Negocio guiado*) so the API returns something readable.
- **MinMax normalization** before clustering, so that "total minutes" does not weigh more
  than "completed courses" just because of its scale.

## Files

| File | What it does |
|---|---|
| `generate_demo_data.py` | Generates a synthetic catalog and synthetic events with three distinct user profiles |
| `predictive_model.py` | Features, clustering, similarity and recommendation logic |
| `api.py` | FastAPI: `/users`, `/recommend/{user_id}`, `/health` |
| `ui.py` | Streamlit interface that consumes the API |
| `data/` | Demo data already generated, so you can start without any previous steps |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: regenerate the demo data
python generate_demo_data.py

# Try the model from the console
python predictive_model.py

# API (trains on startup) and UI
uvicorn api:app --port 8001
streamlit run ui.py
```

```bash
curl http://127.0.0.1:8001/recommend/U064
```

## Stack

Python · pandas · scikit-learn (KMeans, cosine similarity) · FastAPI · Streamlit
