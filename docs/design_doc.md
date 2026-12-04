# BioTrove Family Classifier - Design Document

## 1. Problem Statement
Build an image classifier that identifies the taxonomic family of a
biodiversity photo (10 families), using a pretrained CNN fine-tuned on a
subset of the BioTrove dataset, and serve it through a REST API in a
Docker container.

## 2. Data
Source: Kaggle competition "biotrove-clustering" (BioTrove subset).
49,633 images with a family-level taxonomic label (179 families spanning
plants, fungi, lichens, insects, fish and birds).
Subset used: 10 families, 400 images each (4,000 images), selected as the
10 largest families by image count.
Known issues: images are wild photographs with varying framing; in some the
target organism is small or absent, so labels are noisy. Visually similar families (two reef-fish families, two lichen families) were
expected to be the main source of confusion; the results confirm this.


## 3. Modeling
Backbone: ResNet18 pretrained on ImageNet, final layer replaced with a
10-class head. Split: stratified 70/15/15 (seed 42).
Phase 1 (head only, 5 epochs, lr 1e-3): val accuracy 86.2%.
Phase 2 (full fine-tune, 5 epochs, lr 1e-4): best val accuracy 92.3%.
Final test accuracy: 89.8% (539/600) from the run that produced the deployed
model. An earlier run of the same notebook gave 90.3%; the difference comes
from run-to-run variation in training.


## 4. Error Analysis
Test accuracy 89.8% (539/600). Most errors fall into two visually similar
pairs: Epinephelidae/Acanthuridae (15 errors, both reef fish) and
Physciaceae/Lobariaceae (12 errors, both lichens). Betulaceae errors are
spread across several classes. Inspection of misclassified images shows
many are photos where the organism is small, partly hidden, a close-up of
one body part, or absent (e.g. microscope slides, forest trails), i.e. noisy
labels rather than purely model failures.
Next steps: higher-resolution input, stronger augmentation, and cleaning
low-quality images. (The confidence-gap rule for the "uncertain" flag was
implemented, see Section 8.)

## 5. Deployment
Packaged as a Docker image (python:3.12-slim, CPU-only PyTorch) serving a
FastAPI app on port 8000. Deployed on Render.com (Docker SDK).
Endpoints: GET /health, POST /predict (JPEG/PNG, max 5 MB, top_k),
GET /docs. Low-confidence predictions are flagged with "uncertain".
Limitations: free tier cold starts; CPU-only inference.
Hugging Face Docker Spaces required a paid plan, which is a real trade-off in the deployment decision.

## Architecture
Kaggle data -> training (PyTorch, Kaggle GPU) -> model.pt -> FastAPI ->
Docker -> Render -> client


## 6. Results and Performance
Test accuracy 89.8% (539/600). API latency on a free Render CPU instance:
median about 4.4 s end-to-end (range 4.0-5.5 s, 10 requests, warm service).
Production target is under 500 ms, reachable with ONNX Runtime, more CPU
or smaller input sizes.

## 7. Testing
pytest suite (FastAPI TestClient) covers /health and rejection of
non-image uploads.

## 8. Decisions and Trade-offs
- ResNet18: small, fast CPU image, good transfer-learning baseline.
- Hugging Face Docker Spaces required a paid plan, so Render was used.
- Error analysis showed near-ties between similar families were not
  flagged, so a top-1/top-2 margin rule (< 0.2) was added.

## 9. Risks and Future Work
Risks: noisy labels, unrelated images still get a family, overconfident
softmax scores, free-tier cold starts.
Future work: more classes, higher resolution, cleaning low-quality
images, ONNX Runtime, and a clustering / similar-image endpoint.