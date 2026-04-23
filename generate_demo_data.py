import csv
import random
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
CATALOG_PATH = DATA_DIR / "catalog.csv"
EVENTS_PATH = DATA_DIR / "events.csv"

TOPICS = ["Python", "Datos", "IA", "Cloud", "Web", "Negocio"]
LEVELS = ["Basico", "Intermedio", "Avanzado"]

COURSE_NAMES = {
    "Python": ["Python 1", "Python 2", "Python 3", "Automatizacion Python", "APIs con Python"],
    "Datos": ["Datos 1", "Datos 2", "SQL Analitico", "Pandas Aplicado", "Visualizacion de Datos"],
    "IA": ["IA 1", "IA 2", "IA 3", "Modelos Predictivos", "NLP Basico"],
    "Cloud": ["Cloud 1", "Cloud 2", "AWS Fundamentos", "Docker y Despliegue", "MLOps Basico"],
    "Web": ["Web 1", "Web 2", "FastAPI Practico", "Frontend Basico", "Dashboards Web"],
    "Negocio": ["Negocio 1", "Negocio 2", "Producto Digital", "Analitica de Negocio", "Liderazgo Tech"],
}

USER_PROFILES = {
    "data_ia": {
        "topics": ["Datos", "IA"],
        "progress_preferred": (0.72, 0.98),
        "progress_other": (0.05, 0.35),
        "rating": (4.0, 5.0),
        "minutes": (25, 80),
    },
    "cloud_web": {
        "topics": ["Cloud", "Web"],
        "progress_preferred": (0.65, 0.96),
        "progress_other": (0.05, 0.30),
        "rating": (3.8, 4.9),
        "minutes": (20, 75),
    },
    "python_business": {
        "topics": ["Python", "Negocio"],
        "progress_preferred": (0.60, 0.94),
        "progress_other": (0.05, 0.28),
        "rating": (3.7, 4.8),
        "minutes": (15, 65),
    },
}


def build_catalog():
    rows = []
    course_number = 1

    for topic, names in COURSE_NAMES.items():
        for name in names:
            rows.append(
                {
                    "course_id": f"C{course_number:03d}",
                    "course_name": name,
                    "topic": topic,
                    "level": random.choice(LEVELS),
                }
            )
            course_number += 1

    return rows


def choose_profile(user_number: int) -> str:
    if user_number <= 80:
        return "data_ia"
    if user_number <= 120:
        return "cloud_web"
    return "python_business"


def build_events(catalog_rows):
    topic_to_courses = {}

    for course in catalog_rows:
        topic_to_courses.setdefault(course["topic"], []).append(course)

    event_rows = []
    session_id = 1

    for user_number in range(1, 161):
        user_id = f"U{user_number:03d}"
        profile_name = choose_profile(user_number)
        profile = USER_PROFILES[profile_name]
        session_count = random.randint(12, 18)
        preferred_topics = profile["topics"]
        other_topics = [topic for topic in TOPICS if topic not in preferred_topics]

        for _ in range(session_count):
            preferred_session = random.random() < 0.85

            if preferred_session:
                topic = random.choice(preferred_topics)
                progress = round(random.uniform(*profile["progress_preferred"]), 2)
            else:
                topic = random.choice(other_topics)
                progress = round(random.uniform(*profile["progress_other"]), 2)

            course = random.choice(topic_to_courses[topic])
            rating = round(random.uniform(*profile["rating"]), 1)
            session_minutes = random.randint(*profile["minutes"])

            event_rows.append(
                {
                    "session_id": f"S{session_id:05d}",
                    "user_id": user_id,
                    "course_id": course["course_id"],
                    "course_name": course["course_name"],
                    "topic": topic,
                    "progress": progress,
                    "completed": int(progress >= 0.80),
                    "rating": rating,
                    "session_minutes": session_minutes,
                }
            )
            session_id += 1

    return event_rows


def save_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    random.seed(42)

    catalog_rows = build_catalog()
    event_rows = build_events(catalog_rows)

    save_csv(
        CATALOG_PATH,
        catalog_rows,
        ["course_id", "course_name", "topic", "level"],
    )
    save_csv(
        EVENTS_PATH,
        event_rows,
        [
            "session_id",
            "user_id",
            "course_id",
            "course_name",
            "topic",
            "progress",
            "completed",
            "rating",
            "session_minutes",
        ],
    )

    print(f"Catalogo generado: {CATALOG_PATH}")
    print(f"Eventos generados: {EVENTS_PATH}")
    print(f"Cursos: {len(catalog_rows)}")
    print(f"Interacciones: {len(event_rows)}")
