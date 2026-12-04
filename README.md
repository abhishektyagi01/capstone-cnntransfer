# BioTrove Family Classifier

Transfer-learning image classifier (ResNet18) that predicts the taxonomic
family of a wildlife photo (10 families: fish, birds, insects, lichens,
fungi, plants). Served via FastAPI, packaged in Docker, deployed on Render.

**Live API:** https://capstone-cnntransfer.onrender.com/docs  (free tier: first request may take ~1 min to wake)

## Results
- Test accuracy: 89.8% (539/600), 10 balanced classes
- Head-only baseline: 86.2% val accuracy; full fine-tune: 92.3% best val
- Main confusions: two reef-fish families, two lichen families (see docs/confusion_matrix.png)
- API latency on free-tier CPU: about 4.4 s median end-to-end.

## Architecture
Kaggle data -> train (PyTorch, Kaggle GPU) -> model.pt -> FastAPI -> Docker -> Render -> client

## API
| Endpoint | Description |
|---|---|
| GET /health | Service status |
| POST /predict?top_k=3 | Upload JPEG/PNG (max 5 MB), returns top-k families and an `uncertain` flag |
| GET /docs | Interactive Swagger UI |

`uncertain` is true when top-1 confidence < 0.4 or the top-1/top-2 gap < 0.2.

## Example request
```bash
curl -X POST "https://capstone-cnntransfer.onrender.com/predict?top_k=3" \
  -F "file=@image.jpg;type=image/jpeg"
```
```json
{"predictions":[{"label":"Epinephelidae","confidence":0.5947},
 {"label":"Acanthuridae","confidence":0.4052},
 {"label":"Physciaceae","confidence":0.0}],"uncertain":true}
```

## Run locally
Run tests with python -m pytest.
```bash
python -m venv venv && venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Run with Docker
```bash
docker build -t biotrove-api .
docker run -p 8000:8000 biotrove-api
```

## Limitations
Only 10 families, so unrelated images still get a family (use `uncertain`);
noisy labels in the source data; softmax scores are overconfident;
free-tier cold starts.