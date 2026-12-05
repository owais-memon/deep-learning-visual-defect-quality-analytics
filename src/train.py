import os
import sys
import argparse

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from src.preprocessing import create_data_loaders, CLASSES
from src.model import CustomCNN, TransferCNN, train_one_epoch, evaluate_model

def parse_args():
    parser = argparse.ArgumentParser(description="Train Steel Surface Defect Classification Models")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to raw NEU-DET images")
    parser.add_argument("--model-type", type=str, default="both", choices=["baseline", "transfer", "both"], help="Model type to train")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--img-size", type=int, default=200, help="Image resolution")
    return parser.parse_args()

def train_model(model_type, train_loader, val_loader, test_loader, epochs, lr, device, save_dir):
    print(f"\n==========================================")
    print(f"  Training Model Architecture: {model_type.upper()}")
    print(f"==========================================")

    if model_type == "transfer":
        model = TransferCNN(num_classes=len(CLASSES), pretrained=True)
        save_path = os.path.join(save_dir, "transfer_resnet18.pth")
    else:
        model = CustomCNN(num_classes=len(CLASSES))
        save_path = os.path.join(save_dir, "baseline_cnn.pth")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]

        print(f"Epoch [{epoch}/{epochs}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best checkpoint to {save_path}")

    print("\n--- Final Test Set Evaluation ---")
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
    
    test_metrics = evaluate_model(model, test_loader, criterion, device)
    print(f"Test Accuracy  : {test_metrics['accuracy']*100:.2f}%")
    print(f"Test Precision : {test_metrics['precision']:.4f}")
    print(f"Test Recall    : {test_metrics['recall']:.4f}")
    print(f"Test F1-Score  : {test_metrics['f1_score']:.4f}")
    print("Confusion Matrix:")
    print(test_metrics["confusion_matrix"])

    return save_path

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_dir = os.path.join(project_root, "models")
    os.makedirs(save_dir, exist_ok=True)

    train_loader, val_loader, test_loader = create_data_loaders(
        raw_data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size
    )

    if train_loader is None:
        print("Error: Could not load NEU-DET image dataset.")
        return

    if args.model_type in ["baseline", "both"]:
        train_model("baseline", train_loader, val_loader, test_loader, args.epochs, args.lr, device, save_dir)

    if args.model_type in ["transfer", "both"]:
        train_model("transfer", train_loader, val_loader, test_loader, args.epochs, args.lr, device, save_dir)

    print("\nModel training workflow completed successfully!")

if __name__ == "__main__":
    main()
