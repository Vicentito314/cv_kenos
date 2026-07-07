"""
Fase 2 — Interfaz web con Streamlit
Recruiter Assistant: sube un CV, pega una oferta y obtén el análisis de match.

Ejecutar con:
    streamlit run app.py
"""

import os
import json
import io

import streamlit as st
import PyPDF2
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ─────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────
load_dotenv()
MODEL = "gemini-2.5-flash"

st.set_page_config(
    page_title="Recruiter Assistant",
    page_icon="🧑‍💼",
    layout="centered",
)


@st.cache_resource
def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)
# ─────────────────────────────────────
# 1. LECTURA DE ARCHIVOS (PDF o TXT) desde un archivo subido en Streamlit
# ─────────────────────────────────────
def leer_cv(uploaded_file) -> str:
    """Extrae texto de un CV subido (PDF o TXT) a través de st.file_uploader."""
    nombre = uploaded_file.name.lower()

    if nombre.endswith(".pdf"):
        texto = ""
        lector = PyPDF2.PdfReader(io.BytesIO(uploaded_file.getvalue()))
        for pagina in lector.pages:
            texto += pagina.extract_text() or ""
        return texto.strip()

    elif nombre.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8").strip()

    else:
        raise ValueError("Formato no soportado. Usa .pdf o .txt")
# ─────────────────────────────────────
# 2. ESQUEMA JSON (misma estructura que en la Fase 1)
# ─────────────────────────────────────
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "nombre_candidato": {"type": "string"},
        "puntuacion_match": {"type": "integer"},
        "nivel_match": {
            "type": "string",
            "enum": ["Excelente", "Bueno", "Parcial", "Bajo"],
        },
        "resumen_general": {"type": "string"},
        "puntos_fuertes": {"type": "array", "items": {"type": "string"}},
        "puntos_debiles": {"type": "array", "items": {"type": "string"}},
        "requisitos_no_cubiertos": {"type": "array", "items": {"type": "string"}},
        "preguntas_entrevista_tecnica": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pregunta": {"type": "string"},
                    "motivo": {"type": "string"},
                },
                "required": ["pregunta", "motivo"],
            },
        },
        "recomendacion": {
            "type": "string",
            "enum": ["Recomendado", "Recomendado con reservas", "No recomendado"],
        },
        "advertencias": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "nombre_candidato",
        "puntuacion_match",
        "nivel_match",
        "resumen_general",
        "puntos_fuertes",
        "puntos_debiles",
        "requisitos_no_cubiertos",
        "preguntas_entrevista_tecnica",
        "recomendacion",
        "advertencias",
    ],
}
# ─────────────────────────────────────
# 3. SYSTEM PROMPT (idéntico a la Fase 1)
# ─────────────────────────────────────
SYSTEM_PROMPT = """
Eres un Technical Recruiter Assistant con 15 años de experiencia evaluando
encaje candidato-puesto en roles tecnológicos. Tu análisis debe ser riguroso,
objetivo y basado únicamente en evidencia textual, nunca en suposiciones.

Analiza el CV y la oferta que recibirás y devuelve la evaluación siguiendo
estrictamente el esquema JSON proporcionado.

Escala de puntuación:
- 90-100: cumple prácticamente todos los requisitos duros y blandos.
- 70-89: cumple los requisitos duros clave, con alguna carencia menor.
- 40-69: cumple parcialmente, con carencias relevantes en requisitos duros.
- 0-39: no cumple los requisitos duros fundamentales del puesto.

Reglas:
- Nunca inventes tecnologías, empresas, fechas o titulaciones que no estén en el CV.
- Si el CV parece vacío, corrupto o con extracción fallida, indícalo en
  "advertencias" y pon puntuacion_match a 0 con nivel_match "Bajo".
- Las preguntas de entrevista deben apuntar a validar puntos débiles o zonas
  grises detectadas, nunca preguntas genéricas tipo "Háblame de ti".
- No hagas juicios sobre edad, género, nacionalidad u otros datos no
  relacionados con la competencia profesional.
- Responde siempre en español.
"""
# ─────────────────────────────────────
# 4. LLAMADA A GEMINI
# ─────────────────────────────────────
def analizar_candidato(client, cv_text: str, job_description: str) -> dict:
    prompt = f"""
CV_CANDIDATO:
\"\"\"
{cv_text}
\"\"\"

DESCRIPCION_OFERTA:
\"\"\"
{job_description}
\"\"\"
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.2,
        ),
    )

    try:
        return json.loads(response.text)
    except json.JSONDecodeError:
        return {"error": "La IA no devolvió un JSON válido", "raw": response.text}
# ─────────────────────────────────────
# 5. RENDERIZADO DEL RESULTADO EN STREAMLIT
# ─────────────────────────────────────
NIVEL_COLOR = {
    "Excelente": "🟢",
    "Bueno": "🟡",
    "Parcial": "🟠",
    "Bajo": "🔴",
}


def mostrar_resultado(resultado: dict):
    if "error" in resultado:
        st.error(resultado["error"])
        with st.expander("Ver respuesta cruda de la IA"):
            st.code(resultado.get("raw", ""))
        return

    st.subheader(f"👤 {resultado['nombre_candidato']}")

    col1, col2 = st.columns(2)
    col1.metric("Puntuación de match", f"{resultado['puntuacion_match']}/100")
    emoji = NIVEL_COLOR.get(resultado["nivel_match"], "⚪")
    col2.metric("Nivel", f"{emoji} {resultado['nivel_match']}")

    st.write(resultado["resumen_general"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**✅ Puntos fuertes**")
        for p in resultado["puntos_fuertes"]:
            st.markdown(f"- {p}")
    with c2:
        st.markdown("**⚠️ Puntos débiles**")
        for p in resultado["puntos_debiles"]:
            st.markdown(f"- {p}")

    if resultado["requisitos_no_cubiertos"]:
        st.markdown("**❌ Requisitos no cubiertos**")
        for r in resultado["requisitos_no_cubiertos"]:
            st.markdown(f"- {r}")

    st.markdown("**🎤 Preguntas para entrevista técnica**")
    for i, q in enumerate(resultado["preguntas_entrevista_tecnica"], 1):
        with st.expander(f"{i}. {q['pregunta']}"):
            st.write(f"**Motivo:** {q['motivo']}")

    recomendacion = resultado["recomendacion"]
    if recomendacion == "Recomendado":
        st.success(f"🏁 Recomendación: {recomendacion}")
    elif recomendacion == "Recomendado con reservas":
        st.warning(f"🏁 Recomendación: {recomendacion}")
    else:
        st.error(f"🏁 Recomendación: {recomendacion}")

    if resultado["advertencias"]:
        st.markdown("**🚩 Advertencias**")
        for a in resultado["advertencias"]:
            st.markdown(f"- {a}")

    st.download_button(
        "💾 Descargar resultado en JSON",
        data=json.dumps(resultado, indent=2, ensure_ascii=False),
        file_name="resultado_analisis.json",
        mime="application/json",
    )
# ─────────────────────────────────────
# 6. INTERFAZ PRINCIPAL
# ─────────────────────────────────────
def main():
    st.title("🧑‍💼 Recruiter Assistant")
    st.caption("Sube un CV y una oferta, y obtén un análisis de match con IA.")

    client = get_client()
    if client is None:
        st.error(
            "No se encontró GEMINI_API_KEY. Crea un archivo .env con "
            "GEMINI_API_KEY=tu_clave en la misma carpeta que este script."
        )

    uploaded_file = st.file_uploader(
        "📄 Sube el CV del candidato (PDF o TXT)",
        type=["pdf", "txt"],
    )

    oferta = st.text_area(
        "📝 Pega aquí la descripción de la oferta",
        height=220,
        placeholder="Ej: Buscamos un desarrollador backend con 3+ años de experiencia en Python...",
    )

    analizar = st.button("🔍 Analizar", type="primary", use_container_width=True)

    if analizar:
        if client is None:
            st.stop()
        if uploaded_file is None:
            st.warning("Por favor, sube un CV antes de analizar.")
            st.stop()
        if not oferta.strip():
            st.warning("Por favor, pega la descripción de la oferta antes de analizar.")
            st.stop()

        with st.spinner("Leyendo el CV..."):
            try:
                cv_texto = leer_cv(uploaded_file)
            except ValueError as e:
                st.error(str(e))
                st.stop()

        if not cv_texto:
            st.warning(
                "No se pudo extraer texto del CV (puede ser un PDF escaneado como imagen)."
            )

        with st.spinner("Analizando candidato con IA... esto puede tardar unos segundos"):
            resultado = analizar_candidato(client, cv_texto, oferta)

        st.session_state["resultado"] = resultado

    if "resultado" in st.session_state:
        mostrar_resultado(st.session_state["resultado"])