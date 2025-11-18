from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

from modelo import analizar_imagen

app = FastAPI(
    title="API Análisis de Contaminación en Imágenes",
    version="0.1.0"
)

# === CORS (para desarrollo: permitir todo) ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # en producción ya lo limitas
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === ENDPOINT ===
@app.post("/analizar-imagen")
async def endpoint_analizar_imagen(file: UploadFile = File(...)):
    contenido = await file.read()

    try:
        image = Image.open(io.BytesIO(contenido)).convert("RGB")
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "No se pudo abrir la imagen. Verifica el formato."}
        )

    resultado_ml = analizar_imagen(image)

    respuesta = {
        "contaminacion": resultado_ml.get("nivel_contaminacion"),
        "tipos": resultado_ml.get("tipos", []),
        "descripcion": resultado_ml.get("descripcion_es"),
        "caption_modelo": resultado_ml.get("caption"),
    }

    return JSONResponse(content=respuesta)
