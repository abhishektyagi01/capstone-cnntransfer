import io
import json

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class Predictor:
    def __init__(self, model_path, class_names_path, preprocess_path):
        with open(class_names_path) as f:
            self.class_names = json.load(f)
        with open(preprocess_path) as f:
            cfg = json.load(f)

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        state = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()

        self.tf = transforms.Compose([
            transforms.Resize(cfg["resize"]),
            transforms.CenterCrop(cfg["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(cfg["mean"], cfg["std"]),
        ])

    def predict(self, image_bytes, top_k=3):
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self.tf(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        k = min(top_k, len(self.class_names))
        conf, idx = probs.topk(k)
        return [
            {"label": self.class_names[i], "confidence": round(c, 4)}
            for c, i in zip(conf.tolist(), idx.tolist())
        ]