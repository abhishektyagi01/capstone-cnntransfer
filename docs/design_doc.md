# BioTrove Species Classifier - Design Document

## 1. Problem Statement
Build an image classifier that identifies the species of a biodiversity
image (10 classes), using a pretrained CNN fine-tuned on a subset of the
BioTrove dataset, and serve it through a REST API in a Docker container.

## 2. Data
Source: Kaggle competition "biotrove-clustering" (BioTrove subset).
49,633 images with a family-level taxonomic label (179 families spanning
plants, fungi, lichens, insects, fish and birds).
Subset used: 10 families, 400 images each (4,000 images), selected as the
10 largest families by image count.
Known issues: images are wild photographs with varying framing; in some the
target organism is small or absent, so labels are noisy. Visually similar
families (e.g. two lichen families, two dragonfly families) are expected to be
the main source of confusion.


## 3. Modeling
Backbone: ResNet18 pretrained on ImageNet, final layer replaced with a
10-class head. Split: stratified 70/15/15 (seed 42).
Phase 1 (head only, 5 epochs, lr 1e-3): val accuracy 86.2%.
Phase 2 (full fine-tune, 5 epochs, lr 1e-4): best val accuracy 92.3%.
Final test accuracy: 90.3% (macro F1 0.903).
Observation: training accuracy reached 97.7% while validation accuracy
peaked at epoch 3, indicating overfitting; the best-validation checkpoint
is used.


## 4. Error Analysis
Test accuracy 89.8% (539/600). Most errors fall into two visually similar
pairs: Epinephelidae/Acanthuridae (15 errors, both reef fish) and
Physciaceae/Lobariaceae (12 errors, both lichens). Betulaceae errors are
spread across several classes. Inspection of misclassified images shows
many are photos where the organism is small, partly hidden, a close-up of
one body part, or absent (e.g. microscope slides, forest trails), i.e. noisy
labels rather than purely model failures.
Next steps: higher-resolution input, stronger augmentation, cleaning
low-quality images, and a confidence-gap rule for the "uncertain" flag.

## 5. Deployment
Packaged as a Docker image (python:3.12-slim, CPU-only PyTorch) serving a
FastAPI app on port 8000. Deployed on Render.com (Docker SDK).
Endpoints: GET /health, POST /predict (JPEG/PNG, max 5 MB, top_k),
GET /docs. Low-confidence predictions are flagged with "uncertain".
Limitations: free tier cold starts; CPU-only inference.
Hugging Face Docker Spaces required a paid plan, which is a real trade-off in the deployment decision.


Success metrics: test accuracy 89.8%, macro F1, and API latency (measure it, see below)
Architecture diagram: the flow Kaggle data → training → model.pt → FastAPI → Docker → Render → client
Risks and limitations: noisy labels, only 10 families so unrelated images still get a family, overconfident softmax scores, cold starts on the free tier
Future work: more classes, higher resolution, cleaning bad images, the confidence-gap rule, ONNX for faster inference