import os
import json
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import types
import PyPDF2
import streamlit as st
# ─────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"


# ─────────────────────────────────────
# 1. LECTURA DE ARCHIVOS (PDF o TXT)
# ─────────────────────────────────────
def leer_cv(ruta_archivo: str) -> str:
    """Extrae texto de un CV en PDF, TXT o DOCX."""
    if ruta_archivo.lower().endswith(".pdf"):
        texto = ""
        with open(ruta_archivo, "rb") as f:
            lector = PyPDF2.PdfReader(f)
            for pagina in lector.pages:
                texto += pagina.extract_text() or ""
        return texto.strip()
    
    elif ruta_archivo.lower().endswith(".txt"):
        with open(ruta_archivo, "r", encoding="utf-8") as f:
            return f.read().strip()
            
    elif ruta_archivo.lower().endswith(".docx"):
        doc = Document(ruta_archivo)
        texto = "\n".join([parrafo.text for parrafo in doc.paragraphs])
        return texto.strip()
        
    else:
        raise ValueError("Formato no soportado. Usa .pdf, .txt o .docx")
 
 
# ─────────────────────────────────────
# 2. ESQUEMA JSON (fuerza estructura en el propio backend de Gemini)
# ─────────────────────────────────────
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "nombre_candidato": {"type": "string"},
        "puntuacion_match": {"type": "integer"},
        "nivel_match": {
            "type": "string",
            "enum": ["Excelente", "Bueno", "Parcial", "Bajo"]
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
                    "motivo": {"type": "string"}
                },
                "required": ["pregunta", "motivo"]
            }
        },
        "recomendacion": {
            "type": "string",
            "enum": ["Recomendado", "Recomendado con reservas", "No recomendado"]
        },
        "advertencias": {"type": "array", "items": {"type": "string"}}
    },
    "required": [
        "nombre_candidato", "puntuacion_match", "nivel_match",
        "resumen_general", "puntos_fuertes", "puntos_debiles",
        "requisitos_no_cubiertos", "preguntas_entrevista_tecnica",
        "recomendacion", "advertencias"
    ]
}
 
 
# ─────────────────────────────────────
# 3. SYSTEM PROMPT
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
def analizar_candidato(cv_text: str, job_description: str) -> dict:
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
# 5. IMPRESIÓN LEGIBLE DEL RESULTADO
# ─────────────────────────────────────
def imprimir_resultado(resultado: dict):
    if "error" in resultado:
        print(f"\n⚠️ {resultado['error']}\n{resultado.get('raw', '')}")
        return
 
    print("\n" + "=" * 60)
    print(f"👤 Candidato: {resultado['nombre_candidato']}")
    print(f"📊 Puntuación: {resultado['puntuacion_match']}/100  ({resultado['nivel_match']})")
    print(f"📝 Resumen: {resultado['resumen_general']}")
 
    print("\n✅ Puntos fuertes:")
    for p in resultado["puntos_fuertes"]:
        print(f"  - {p}")
 
    print("\n⚠️ Puntos débiles:")
    for p in resultado["puntos_debiles"]:
        print(f"  - {p}")
 
    if resultado["requisitos_no_cubiertos"]:
        print("\n❌ Requisitos no cubiertos:")
        for r in resultado["requisitos_no_cubiertos"]:
            print(f"  - {r}")
 
    print("\n🎤 Preguntas para entrevista técnica:")
    for i, q in enumerate(resultado["preguntas_entrevista_tecnica"], 1):
        print(f"  {i}. {q['pregunta']}")
        print(f"     → Motivo: {q['motivo']}")
 
    print(f"\n🏁 Recomendación: {resultado['recomendacion']}")
 
    if resultado["advertencias"]:
        print("\n🚩 Advertencias:")
        for a in resultado["advertencias"]:
            print(f"  - {a}")
 
    print("=" * 60 + "\n")
 
 
# ─────────────────────────────────────
# 6. EJECUCIÓN EN TERMINAL
# ─────────────────────────────────────
if __name__ == "__main__":
    ruta_cv = input("Ruta del CV (pdf/docx/txt): ").strip()
 
    print("\nPega la descripción de la oferta y termina con una línea vacía:\n")
    lineas = []
    while True:
        linea = input()
        if linea == "":
            break
        lineas.append(linea)
    oferta = "\n".join(lineas)
 
    cv_texto = leer_cv(ruta_cv)
    resultado = analizar_candidato(cv_texto, oferta)
 
    imprimir_resultado(resultado)
 
    # Guarda también el JSON crudo por si lo necesitas para el frontend después
    with open("ultimo_resultado.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)
    print("💾 Resultado guardado en 'ultimo_resultado.json'")
