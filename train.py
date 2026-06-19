import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import time
from model import get_model
from data_loader import get_data_loaders


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(train_loader), 100.0 * correct / total


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(val_loader), 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description='Trash Classification Training')
    parser.add_argument('-trainList', default='data/one-indexed-files-notrash_train.txt')
    parser.add_argument('-valList', default='data/one-indexed-files-notrash_val.txt')
    parser.add_argument('-testList', default='data/one-indexed-files-notrash_test.txt')
    parser.add_argument('-numClasses', type=int, default=6)
    parser.add_argument('-scaledHeight', type=int, default=256)
    parser.add_argument('-scaledWidth', type=int, default=256)
    parser.add_argument('-batchSize', type=int, default=32)
    parser.add_argument('-dataFolder', default='data/dataset-resized/dataset-resized')
    parser.add_argument('-numEpochs', type=int, default=100)
    parser.add_argument('-learningRate', type=float, default=1e-4)
    parser.add_argument('-lrDecayFactor', type=float, default=0.95)
    parser.add_argument('-lrDecayEvery', type=int, default=10)
    parser.add_argument('-weightDecay', type=float, default=1e-4)
    parser.add_argument('-scale', type=float, default=1.0)
    parser.add_argument('-modelType', default='improved', choices=['original', 'improved'])
    parser.add_argument('-printEvery', type=int, default=1)
    parser.add_argument('-checkpointEvery', type=int, default=20)
    parser.add_argument('-checkpointName', default='checkpoints/checkpoint')
    parser.add_argument('-numWorkers', type=int, default=4)
    args = parser.parse_args()

    # Create checkpoint directory
    os.makedirs(os.path.dirname(args.checkpointName), exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data loaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_data_loaders(
        args.trainList, args.valList, args.testList,
        args.dataFolder, args.batchSize, args.numWorkers,
        args.scaledHeight, args.scaledWidth
    )
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # Model
    print(f"Creating {args.modelType} model...")
    model = get_model(args.modelType, args.numClasses, 3, args.scale)
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learningRate, weight_decay=args.weightDecay)
    scheduler = StepLR(optimizer, step_size=args.lrDecayEvery, gamma=args.lrDecayFactor)

    # Training history
    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []

    best_val_acc = 0.0

    print("Starting training...")
    for epoch in range(1, args.numEpochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step()

        train_loss_history.append(train_loss)
        train_acc_history.append(train_acc)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)

        epoch_time = time.time() - start_time

        if epoch % args.printEvery == 0:
            print(f"Epoch {epoch}/{args.numEpochs} ({epoch_time:.1f}s) - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Save checkpoint
        if epoch % args.checkpointEvery == 0 or epoch == args.numEpochs:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss_history': train_loss_history,
                'train_acc_history': train_acc_history,
                'val_loss_history': val_loss_history,
                'val_acc_history': val_acc_history,
                'args': args
            }
            filename = f"{args.checkpointName}_{epoch}.pt"
            torch.save(checkpoint, filename)
            print(f"Checkpoint saved: {filename}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{args.checkpointName}_best.pt")

    print(f"\nTraining completed. Best Val Acc: {best_val_acc:.2f}%")
    print(f"Final Train Acc: {train_acc_history[-1]:.2f}%")
    print(f"Final Val Acc: {val_acc_history[-1]:.2f}%")

    # Final test evaluation
    _, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Acc: {test_acc:.2f}%")


if __name__ == '__main__':
    main()
