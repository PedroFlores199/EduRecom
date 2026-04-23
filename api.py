from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predictive_model import build_recommendation_payload, build_runtime, get_cluster_name


runtime = build_runtime()
app = FastAPI(
    title="EduRecom ML API",
    description="API REST para el sistema de recomendacion de cursos online",
    version="1.0.0",
)


class RecommendationItem(BaseModel):
    course_id: str
    course_name: str
    topic: str
    score: float


class RecommendationResponse(BaseModel):
    user_id: str
    cluster: str
    recommendations: List[RecommendationItem]


@app.get("/health", summary="Estado del servicio")
async def health_check():
    return {
        "status": "ok",
        "model": "kmeans+hybrid",
    }


@app.get("/users", summary="Usuarios disponibles")
async def get_users():
    return {
        "users": runtime["user_features"].index.tolist(),
    }


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
    summary="Recomendaciones de cursos para un usuario",
)
async def recommend_user(user_id: str):
    if user_id not in runtime["user_features"].index:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")

    cluster_id = int(runtime["user_features"].loc[user_id, "cluster"])
    cluster_name = get_cluster_name(runtime["user_features"], cluster_id)

    recommendations = build_recommendation_payload(user_id, top_n=5)

    return {
        "user_id": user_id,
        "cluster": cluster_name,
        "recommendations": recommendations,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False)
