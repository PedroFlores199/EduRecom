import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores*",
    category=UserWarning,
)

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CATALOG_PATH = DATA_DIR / "catalog.csv"
EVENTS_PATH = DATA_DIR / "events.csv"

catalog = pd.DataFrame()
cluster_users = {}
cluster_by_user = {}
user_similarity = pd.DataFrame()
user_history = {}
user_topic_affinity = pd.DataFrame()
course_name_by_id = {}
recommendation_scores = {}


def load_data():
    catalog = pd.read_csv(CATALOG_PATH)
    events = pd.read_csv(EVENTS_PATH)
    return catalog, events


def build_user_features(events: pd.DataFrame) -> pd.DataFrame:
    events = events.copy()
    if "completed" not in events.columns:
        events["completed"] = (events["progress"] >= 0.80).astype(int)

    base = events.groupby("user_id").agg(
        sessions=("session_id", "nunique"),
        minutes=("session_minutes", "sum"),
        completed=("completed", "sum"),
        rating_mean=("rating", "mean"),
        viewed_courses=("course_id", "nunique"),
    ).fillna(0)

    topic_matrix = events.pivot_table(
        index="user_id",
        columns="topic",
        values="progress",
        aggfunc="mean",
        fill_value=0,
    ).add_prefix("topic_")

    features = base.join(topic_matrix, how="left").fillna(0)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)

    return pd.DataFrame(scaled, index=features.index, columns=features.columns)


def train_cluster_model(features: pd.DataFrame):
    best_k = None
    best_model = None
    best_score = -1.0

    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(features)
        score = silhouette_score(features, labels)

        if score > best_score:
            best_k = k
            best_model = model
            best_score = score

    return best_model, best_k, round(float(best_score), 3)


def train_model(features: pd.DataFrame):
    model, best_k, best_score = train_cluster_model(features)
    clusters = model.predict(features)

    user_features = features.copy()
    user_features["cluster"] = clusters

    similarity = cosine_similarity(features)
    similarity_df = pd.DataFrame(similarity, index=features.index, columns=features.index)

    return model, user_features, similarity_df, best_k, best_score


def build_support_tables(catalog: pd.DataFrame, events: pd.DataFrame):
    user_history = events.groupby("user_id")["course_id"].apply(set).to_dict()
    course_topic = catalog.set_index("course_id")["topic"].to_dict()
    course_name = catalog.set_index("course_id")["course_name"].to_dict()
    popularity = events.groupby("course_id")["user_id"].nunique().to_dict()

    topic_affinity = events.pivot_table(
        index="user_id",
        columns="topic",
        values="progress",
        aggfunc="mean",
        fill_value=0,
    )

    return user_history, course_topic, course_name, popularity, topic_affinity


def prepare_pdf_style_variables(runtime: dict):
    global catalog
    global cluster_users
    global cluster_by_user
    global user_similarity
    global user_history
    global user_topic_affinity
    global course_name_by_id
    global recommendation_scores

    catalog = runtime["catalog"].set_index("course_id").copy()
    catalog["popularity"] = catalog.index.map(lambda course_id: runtime["popularity"].get(course_id, 0))

    cluster_by_user = runtime["user_features"]["cluster"].astype(int).to_dict()
    cluster_users = {}
    for user_id, cluster_id in cluster_by_user.items():
        cluster_users.setdefault(cluster_id, []).append(user_id)

    user_similarity = runtime["similarity_df"]
    user_history = runtime["user_history"]
    user_topic_affinity = runtime["topic_affinity"]
    course_name_by_id = runtime["course_name"]
    recommendation_scores = {}


def assign_cluster_names(profile_by_cluster: pd.DataFrame) -> dict[int, str]:
    names = {}

    for cluster_id, row in profile_by_cluster.iterrows():
        main_topics = [
            topic.replace("topic_", "").lower()
            for topic in row.sort_values(ascending=False).head(2).index
        ]

        if "datos" in main_topics or "ia" in main_topics:
            names[int(cluster_id)] = "Datos e IA"
        elif "cloud" in main_topics or "web" in main_topics:
            names[int(cluster_id)] = "Cloud y Web"
        else:
            names[int(cluster_id)] = "Negocio guiado"

    return names


def get_cluster_name(user_features: pd.DataFrame, cluster_id: int) -> str:
    topic_cols = [col for col in user_features.columns if col.startswith("topic_")]
    profile_by_cluster = user_features.groupby("cluster")[topic_cols].mean()

    if profile_by_cluster.empty or cluster_id not in profile_by_cluster.index:
        return "General"

    cluster_names = assign_cluster_names(profile_by_cluster)
    return cluster_names.get(cluster_id, "General")


def collaborative_vote(course_id: str, neighbors: pd.Series) -> float:
    score = 0.0

    for neighbor_id, similarity in neighbors.items():
        if course_id in user_history.get(neighbor_id, set()):
            score += float(similarity)

    return score


def recommend(user_id: str, top_n: int = 5) -> list[str]:
    global recommendation_scores

    if user_id not in cluster_by_user:
        return []

    same_cluster = cluster_users[cluster_by_user[user_id]]
    neighbors = user_similarity.loc[user_id, same_cluster]
    neighbors = neighbors.drop(user_id, errors="ignore").sort_values(ascending=False).head(15)

    seen = user_history[user_id]
    scores: dict[str, float] = {}

    for course_id in catalog.index:
        if course_id in seen:
            continue

        topic = catalog.loc[course_id, "topic"]
        cf_score = collaborative_vote(course_id, neighbors)
        topic_score = 0.0
        if user_id in user_topic_affinity.index and topic in user_topic_affinity.columns:
            topic_score = float(user_topic_affinity.loc[user_id, topic])

        popularity = float(catalog.loc[course_id, "popularity"])
        scores[course_id] = 0.55 * cf_score + 0.35 * topic_score + 0.10 * popularity

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    recommendation_scores[user_id] = scores

    return [course_id for course_id, _ in ranked[:top_n]]


def build_recommendation_payload(user_id: str, top_n: int = 5) -> list[dict]:
    recommendations = []
    recommended_ids = recommend(user_id, top_n)

    for course_id in recommended_ids:
        recommendations.append(
            {
                "course_id": course_id,
                "course_name": course_name_by_id[course_id],
                "topic": catalog.loc[course_id, "topic"],
                "score": round(float(recommendation_scores[user_id][course_id]), 3),
            }
        )

    return recommendations


def build_runtime():
    catalog_data, events = load_data()
    features = build_user_features(events)
    model, user_features, similarity_df, best_k, best_score = train_model(features)
    history, course_topic, course_name, popularity, topic_affinity = build_support_tables(catalog_data, events)

    runtime = {
        "catalog": catalog_data,
        "events": events,
        "model": model,
        "user_features": user_features,
        "similarity_df": similarity_df,
        "best_k": best_k,
        "best_score": best_score,
        "user_history": history,
        "course_topic": course_topic,
        "course_name": course_name,
        "popularity": popularity,
        "topic_affinity": topic_affinity,
    }
    prepare_pdf_style_variables(runtime)

    return runtime


if __name__ == "__main__":
    runtime = build_runtime()
    sample_user = "U064"

    print(f"K seleccionado: {runtime['best_k']}")
    print(f"Silhouette: {runtime['best_score']}")
    cluster_id = int(runtime["user_features"].loc[sample_user, "cluster"])
    print(f"Cluster del usuario {sample_user}: {get_cluster_name(runtime['user_features'], cluster_id)}")
    print("Recomendaciones de ejemplo:")

    recommendations = build_recommendation_payload(sample_user, top_n=5)

    for recommendation in recommendations:
        print(recommendation)
