import os
import pytest
import torch
import pandas as pd
from PIL import Image
from src.preprocessing import get_transforms
from src.model import CustomCNN, TransferCNN
from app.inference import DefectPredictor

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
BUSINESS_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "business")

def test_data_generation_files_exist():
    expected_files = ["machines.csv", "products.csv", "production.csv", "process_measurements.csv", "defects.csv", "quality_costs.csv"]
    for filename in expected_files:
        filepath = os.path.join(BUSINESS_DATA_DIR, filename)
        assert os.path.exists(filepath), f"File {filename} does not exist in data/business/"
        df = pd.read_csv(filepath)
        assert len(df) > 0, f"File {filename} is empty"

def test_preprocessing_transforms():
    train_tf, val_test_tf = get_transforms(img_size=200)
    dummy_img = Image.new("RGB", (200, 200), color="gray")
    
    transformed_train = train_tf(dummy_img)
    transformed_val = val_test_tf(dummy_img)
    
    assert transformed_train.shape == (3, 200, 200)
    assert transformed_val.shape == (3, 200, 200)

def test_custom_cnn_forward():
    model = CustomCNN(num_classes=6)
    dummy_tensor = torch.randn(2, 3, 200, 200)
    output = model(dummy_tensor)
    assert output.shape == (2, 6)

def test_transfer_cnn_forward():
    model = TransferCNN(num_classes=6, pretrained=False)
    dummy_tensor = torch.randn(2, 3, 200, 200)
    output = model(dummy_tensor)
    assert output.shape == (2, 6)

def test_predictor_pipeline():
    predictor = DefectPredictor(model_type="baseline")
    dummy_img = Image.new("RGB", (200, 200), color="white")
    result = predictor.predict(dummy_img)
    
    assert "defect_type" in result
    assert "confidence" in result
    assert "severity" in result
    assert "action" in result
    assert 0.0 <= result["confidence"] <= 1.0

def test_load_neu_dataset_paths():
    from src.preprocessing import load_neu_dataset_paths
    paths, labels = load_neu_dataset_paths()
    assert len(paths) > 0, "Expected to find NEU-DET images in workspace"
    assert len(paths) == len(labels), "Paths and labels count mismatch"

