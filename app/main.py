from fastapi import FastAPI, File, HTTPException, UploadFile

from app.inference import Predictor

MAX_BYTES = 5 * 1024 * 1024      # 5 MB upload limit
LOW_CONFIDENCE = 0.4             # top-1 below this is flagged uncertain
MIN_MARGIN = 0.2                 # top-1 minus top-2 below this is flagged uncertain

app = FastAPI(title="BioTrove Family Classifier", version="1.1")

# Loaded once at startup, not on every request
predictor = Predictor(
    "models/model.pt", "models/class_names.json", "models/preprocess.json"
)


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(predictor.class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(400, "Upload a JPEG or PNG image")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 5 MB)")
    try:
        preds = predictor.predict(data, max(top_k, 2))
    except Exception:
        raise HTTPException(400, "Could not read the image file")

    uncertain = (
        preds[0]["confidence"] < LOW_CONFIDENCE
        or preds[0]["confidence"] - preds[1]["confidence"] < MIN_MARGIN
    )
    return {"predictions": preds[:top_k], "uncertain": uncertain}