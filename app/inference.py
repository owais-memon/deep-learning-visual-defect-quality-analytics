import os
import sys

# Ensure root project directory is in Python path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from src.preprocessing import CLASSES, IDX_TO_CLASS
from src.model import CustomCNN, TransferCNN

# Business Rule Map
DEFECT_BUSINESS_RULES = {
    "crazing": {
        "description": "Network of fine cracks caused by thermal fatigue or high rolling temperatures.",
        "severity": "High",
        "action": "Quarantine batch immediately. Inspect cooling system & reduce rolling temperature.",
        "default_cost_impact": "Rework / Scrap"
    },
    "inclusion": {
        "description": "Non-metallic particles trapped in the metal matrix.",
        "severity": "Medium",
        "action": "Perform ultrasonic inspection. Trim defective coil segment.",
        "default_cost_impact": "Rework"
    },
    "patches": {
        "description": "Irregular local surface discoloration or oxide scale accumulation.",
        "severity": "Low",
        "action": "Surface grinding / re-cleaning batch.",
        "default_cost_impact": "Minor Rework"
    },
    "pitted_surface": {
        "description": "Cavities or small depressions on the steel surface from roll wear.",
        "severity": "High",
        "action": "Stop line for roll change. Scrap severely pitted sections.",
        "default_cost_impact": "Scrap & Line Downtime"
    },
    "rolled-in_scale": {
        "description": "Iron oxide scale pressed into the surface during hot rolling.",
        "severity": "Medium",
        "action": "Increase descaling water pressure. Adjust roll gap.",
        "default_cost_impact": "Rework"
    },
    "scratches": {
        "description": "Linear grooves caused by mechanical contact or worn guide rolls.",
        "severity": "Medium",
        "action": "Inspect guide rolls for debris or mechanical misalignment.",
        "default_cost_impact": "Rework"
    }
}

class DefectPredictor:
    def __init__(self, model_path=None, model_type="transfer", device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if model_type == "transfer":
            self.model = TransferCNN(num_classes=6, pretrained=False)
            default_weights = os.path.join(ROOT_DIR, "models", "transfer_resnet18.pth")
        else:
            self.model = CustomCNN(num_classes=6)
            default_weights = os.path.join(ROOT_DIR, "models", "baseline_cnn.pth")

        target_path = model_path if model_path else default_weights

        if target_path and os.path.exists(target_path):
            self.model.load_state_dict(torch.load(target_path, map_location=self.device))
            print(f"Loaded trained model weights from {target_path}")
        else:
            print(f"Model weights not found at '{target_path}'. Operating with default architectural weights.")

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((200, 200)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])

    def predict(self, image_pil):
        # Convert grayscale to RGB if needed
        if image_pil.mode != "RGB":
            image_pil = image_pil.convert("RGB")

        tensor_img = self.transform(image_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)[0]
            top_prob, top_idx = torch.max(probabilities, dim=0)

        class_name = IDX_TO_CLASS[top_idx.item()]
        confidence = float(top_prob.cpu().numpy())
        
        all_probs = {IDX_TO_CLASS[i]: float(probabilities[i].cpu().numpy()) for i in range(len(CLASSES))}
        business_rule = DEFECT_BUSINESS_RULES.get(class_name, {})

        return {
            "defect_type": class_name,
            "confidence": confidence,
            "all_probabilities": all_probs,
            "severity": business_rule.get("severity", "Unknown"),
            "description": business_rule.get("description", ""),
            "action": business_rule.get("action", ""),
            "cost_impact": business_rule.get("default_cost_impact", "")
        }
