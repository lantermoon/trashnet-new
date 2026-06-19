import torch
import torch.nn as nn
import argparse
from model import get_model
from data_loader import get_data_loaders


def test(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return running_loss / len(test_loader), 100.0 * correct / total, all_predictions, all_labels


def main():
    parser = argparse.ArgumentParser(description='Trash Classification Testing')
    parser.add_argument('-testList', default='data/one-indexed-files-notrash_test.txt')
    parser.add_argument('-valList', default='data/one-indexed-files-notrash_val.txt')
    parser.add_argument('-trainList', default='data/one-indexed-files-notrash_train.txt')
    parser.add_argument('-numClasses', type=int, default=6)
    parser.add_argument('-scaledHeight', type=int, default=256)
    parser.add_argument('-scaledWidth', type=int, default=256)
    parser.add_argument('-batchSize', type=int, default=32)
    parser.add_argument('-dataFolder', default='data/dataset-resized/dataset-resized')
    parser.add_argument('-scale', type=float, default=1.0)
    parser.add_argument('-modelType', default='improved', choices=['original', 'improved'])
    parser.add_argument('-checkpoint', default='checkpoints/checkpoint_best.pt')
    parser.add_argument('-numWorkers', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data loaders
    print("Loading data...")
    _, val_loader, test_loader = get_data_loaders(
        args.trainList, args.valList, args.testList,
        args.dataFolder, args.batchSize, args.numWorkers,
        args.scaledHeight, args.scaledWidth
    )

    # Model
    print(f"Loading {args.modelType} model from checkpoint...")
    model = get_model(args.modelType, args.numClasses, 3, args.scale)

    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print(f"Warning: Checkpoint {args.checkpoint} not found, using untrained model")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Test
    print("Running evaluation...")
    test_loss, test_acc, predictions, labels = test(model, test_loader, criterion, device)
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")

    # Confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report
    import numpy as np

    cm = confusion_matrix(labels, predictions)
    print(f"\nConfusion Matrix:")
    print(cm)

    target_names = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']
    print(f"\nClassification Report:")
    print(classification_report(labels, predictions, target_names=target_names))

    # Per-class accuracy
    print(f"\nPer-class Accuracy:")
    for i, name in enumerate(target_names):
        class_correct = cm[i, i]
        class_total = cm[i, :].sum()
        if class_total > 0:
            print(f"  {name}: {100.0 * class_correct / class_total:.2f}%")


if __name__ == '__main__':
    import os
    main()
