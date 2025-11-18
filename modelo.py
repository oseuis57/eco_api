from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

# Cargar modelo BLIP una sola vez
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)


def generar_caption(image: Image.Image) -> str:
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=40)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption


def clasificar_contaminacion_desde_caption(caption: str) -> dict:
    texto = caption.lower()
    tipos = []

    if any(w in texto for w in ["trash", "garbage", "litter", "waste", "basura", "residuos"]):
        tipos.append("basura_solida")

    if any(w in texto for w in ["smoke", "smog", "haze", "fumes", "humo"]):
        tipos.append("contaminacion_aire")

    if any(w in texto for w in ["river", "lake", "lagoon", "sea", "ocean",
                                "water", "rio", "laguna", "mar", "agua"]):
        tipos.append("contaminacion_agua")

    if any(w in texto for w in ["oil", "stain", "spill", "derrame", "mancha"]):
        tipos.append("contaminacion_suelo")

    nivel = "ninguna"
    if tipos:
        if any(w in texto for w in ["a lot", "many", "large", "pile", "full",
                                    "covered", "heavy", "gran", "mucha"]):
            nivel = "alta"
        else:
            nivel = "moderada"

    return {
        "nivel_contaminacion": nivel,
        "tipos": tipos
    }


def armar_descripcion_es(contaminacion: str, tipos: list, caption: str) -> str:
    etiquetas = []

    if "basura_solida" in tipos:
        etiquetas.append("basura o residuos sólidos")
    if "contaminacion_aire" in tipos:
        etiquetas.append("contaminación del aire por humo")
    if "contaminacion_agua" in tipos:
        etiquetas.append("posible contaminación del agua")
    if "contaminacion_suelo" in tipos:
        etiquetas.append("posible contaminación del suelo")

    if not tipos or contaminacion == "ninguna":
        return "No se observa contaminación significativa en la imagen."

    texto_tipos = ", ".join(etiquetas)
    return f"Se observa {texto_tipos} con un nivel de contaminación {contaminacion}."


def analizar_imagen(image: Image.Image) -> dict:
    caption = generar_caption(image)
    info_cont = clasificar_contaminacion_desde_caption(caption)

    descripcion_es = armar_descripcion_es(
        info_cont["nivel_contaminacion"],
        info_cont["tipos"],
        caption
    )

    return {
        "caption": caption,
        "nivel_contaminacion": info_cont["nivel_contaminacion"],
        "tipos": info_cont["tipos"],
        "descripcion_es": descripcion_es,
    }
