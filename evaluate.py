"""
Evaluation script for baby disease detection model
"""
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from baby_screening_baselines import MultiModalNet, MultiModalDataset
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


def evaluate(model, dataloader, device, class_names):
    """Evaluate model and return metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            audios = batch['audio'].to(device)
            videos = batch['video'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, audios, videos)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = 100 * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    
    print(f"\n{'='*50}")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"{'='*50}\n")
    
    # Classification report
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(f"{'':>12}", end="")
    for name in class_names:
        print(f"{name:>12}", end="")
    print()
    for i, name in enumerate(class_names):
        print(f"{name:>12}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i][j]:>12}", end="")
        print()
    
    return accuracy, all_preds, all_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baby disease detection model")
    parser.add_argument("--data_dir", type=str, default="data", help="Base directory containing images/audio/video folders")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--use_video", action="store_true", help="Use video modality")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Data transforms
    test_img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Get num_classes from dataset
    temp_dataset = MultiModalDataset(args.data_dir, split=args.split, img_transform=test_img_transform)
    num_classes = len(temp_dataset.classes)
    class_names = temp_dataset.classes
    
    # Create model
    model = MultiModalNet(num_classes=num_classes, use_video=args.use_video).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    if 'val_acc' in checkpoint:
        print(f"Checkpoint validation accuracy: {checkpoint['val_acc']:.2f}%")

    # Create test dataset with transforms
    test_dataset = MultiModalDataset(
        args.data_dir, 
        split=args.split, 
        img_transform=test_img_transform
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"\nEvaluating on {args.split} set ({len(test_dataset)} samples)...")
    accuracy, preds, labels = evaluate(model, test_loader, device, class_names)
    
    print(f"\n{'='*50}")
    print(f"Evaluation completed!")
    print(f"{'='*50}")

