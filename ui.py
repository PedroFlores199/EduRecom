import requests
import streamlit as st


API_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="EduRecom ML", page_icon=":mortar_board:", layout="centered")
st.title("Recomendador de cursos - EduRecom ML")

try:
    users_response = requests.get(f"{API_URL}/users", timeout=10)
    users_response.raise_for_status()
    users = users_response.json()["users"]
except Exception as exc:
    st.error(f"No se pudo conectar con la API: {exc}")
    st.stop()

selected_user = st.selectbox("Selecciona un usuario", users, index=63 if len(users) > 63 else 0)

if st.button("Obtener recomendaciones"):
    try:
        response = requests.get(f"{API_URL}/recommend/{selected_user}", timeout=10)
        response.raise_for_status()
        payload = response.json()

        st.write("Cluster asignado:", payload["cluster"])
        st.json(payload["recommendations"])

    except Exception as exc:
        st.error(f"Error al pedir recomendaciones: {exc}")
