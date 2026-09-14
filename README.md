# EduRecom — Recomendador híbrido de cursos online

Sistema de recomendación para una plataforma de cursos: agrupa a los usuarios por
comportamiento, busca a los más parecidos dentro de cada grupo y combina lo que
han hecho ellos con los intereses del propio usuario para proponerle los siguientes
cursos. Se sirve por API REST y tiene una interfaz mínima para probarlo.

Proyecto del **Curso de Especialización en Inteligencia Artificial y Big Data**
(módulo de Sistemas de Aprendizaje Automático).

## Cómo recomienda

```mermaid
flowchart LR
    E["events.csv<br/>(sesiones, progreso, rating)"] --> F["Features por usuario<br/>+ afinidad por tema"]
    F --> K["KMeans<br/>k elegido por silhouette"]
    F --> S["Similitud coseno<br/>entre usuarios"]
    K --> N["Vecinos: los 15 más<br/>parecidos del mismo cluster"]
    S --> N
    N --> H["Puntuación híbrida"]
    T["Afinidad por tema"] --> H
    P["Popularidad"] --> H
    H --> R["Top 5 cursos<br/>no vistos"]
```

La puntuación de cada curso candidato es una mezcla de tres señales:

| Señal | Peso | Qué mide |
|---|---|---|
| Filtrado colaborativo | 0,55 | Cuántos vecinos (ponderados por similitud) han hecho ese curso |
| Afinidad por tema | 0,35 | Progreso medio del usuario en el tema del curso |
| Popularidad | 0,10 | Cuántos usuarios distintos lo han cursado |

Los cursos que el usuario ya ha visto quedan fuera.

## Decisiones técnicas

- **El número de clusters no está fijado a mano.** Se prueban de 2 a 6 y se queda el
  que mejor *silhouette* da. Con los datos de demo suele salir 3.
- **Vecinos solo dentro del cluster.** La similitud coseno se calcula entre todos, pero
  los vecinos se buscan dentro del grupo del usuario: evita que un perfil de "Datos e IA"
  reciba recomendaciones de alguien de "Negocio" solo porque coinciden en un curso.
- **Los clusters tienen nombre.** Se bautizan según sus dos temas dominantes
  (*Datos e IA*, *Cloud y Web*, *Negocio guiado*) para que la API devuelva algo legible.
- **Normalización MinMax** antes de agrupar, para que "minutos totales" no pese más que
  "cursos completados" solo por su escala.

## Ficheros

| Fichero | Qué hace |
|---|---|
| `generate_demo_data.py` | Genera catálogo y eventos sintéticos con tres perfiles de usuario diferenciados |
| `predictive_model.py` | Features, clustering, similitud y lógica de recomendación |
| `api.py` | FastAPI: `/users`, `/recommend/{user_id}`, `/health` |
| `ui.py` | Interfaz en Streamlit que consume la API |
| `data/` | Datos de demo ya generados, para arrancar sin pasos previos |

## Ejecución

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Opcional: regenerar los datos de demo
python generate_demo_data.py

# Probar el modelo por consola
python predictive_model.py

# API (entrena al arrancar) y UI
uvicorn api:app --port 8001
streamlit run ui.py
```

```bash
curl http://127.0.0.1:8001/recommend/U064
```

## Stack

Python · pandas · scikit-learn (KMeans, similitud coseno) · FastAPI · Streamlit
