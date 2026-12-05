import os
import glob
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Defect class mapping
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}

def get_transforms(img_size=200):
    """
    Returns image transformation pipelines for training, validation, and testing.
    Augmentations are applied ONLY to the training dataset to prevent data leakage.
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]) # Single channel / grayscale normalized
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])
    
    return train_transform, val_test_transform

class SteelSurfaceDataset(Dataset):
    """Custom PyTorch Dataset for NEU-DET steel surface defect images."""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L') # Load as grayscale (1 channel)
        # Convert to 3-channel RGB for pre-trained CNN backbones if necessary
        image = image.convert('RGB')
        
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def load_neu_dataset_paths(raw_data_dir=None):
    """
    Loads all image file paths and labels from the raw NEU-DET folder.
    Recursively checks candidate subdirectories (e.g. train/images, validation/images).
    """
    image_paths = []
    labels = []
    
    # Candidate base directories to check
    candidates = []
    if raw_data_dir:
        candidates.append(raw_data_dir)
        candidates.append(os.path.join(raw_data_dir, "train", "images"))
        candidates.append(os.path.join(raw_data_dir, "validation", "images"))
        candidates.append(os.path.join(raw_data_dir, "images"))

    # Project default fallbacks
    project_root = os.path.dirname(os.path.dirname(__file__))
    default_base = os.path.join(project_root, "data", "business", "raw", "NEU-DET")
    candidates.extend([
        os.path.join(default_base, "train", "images"),
        os.path.join(default_base, "validation", "images"),
        default_base,
        os.path.join(project_root, "data", "raw", "NEU-DET")
    ])

    found_files_set = set()

    for base_dir in candidates:
        if not os.path.exists(base_dir):
            continue
        for cls_name in CLASSES:
            cls_dir = os.path.join(base_dir, cls_name)
            if not os.path.exists(cls_dir):
                continue
            patterns = [os.path.join(cls_dir, "*.bmp"), os.path.join(cls_dir, "*.jpg"), os.path.join(cls_dir, "*.png")]
            for p in patterns:
                for f in glob.glob(p):
                    if f not in found_files_set:
                        found_files_set.add(f)
                        image_paths.append(f)
                        labels.append(CLASS_TO_IDX[cls_name])

    return image_paths, labels

def create_data_loaders(raw_data_dir=None, batch_size=32, img_size=200, val_ratio=0.15, test_ratio=0.15):
    """
    Splits dataset into 70% Train, 15% Validation, and 15% Test using stratified splitting.
    """
    image_paths, labels = load_neu_dataset_paths(raw_data_dir)
    
    if len(image_paths) == 0:
        dir_name = raw_data_dir if raw_data_dir else "default paths"
        print(f"Warning: No images found in '{dir_name}'. Make sure NEU-DET is present.")
        return None, None, None

    # First split: Train vs Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels, test_size=temp_ratio, stratify=labels, random_state=42
    )

    # Second split: Val vs Test
    relative_test_ratio = test_ratio / temp_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_ratio, stratify=y_temp, random_state=42
    )

    train_tf, val_test_tf = get_transforms(img_size=img_size)

    train_dataset = SteelSurfaceDataset(X_train, y_train, transform=train_tf)
    val_dataset = SteelSurfaceDataset(X_val, y_val, transform=val_test_tf)
    test_dataset = SteelSurfaceDataset(X_test, y_test, transform=val_test_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Dataset split complete: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    return train_loader, val_loader, test_loader
