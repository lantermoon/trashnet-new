import matplotlib.pyplot as plt
import argparse
import os


def plot_training_history(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    train_loss = checkpoint.get('train_loss_history', [])
    train_acc = checkpoint.get('train_acc_history', [])
    val_loss = checkpoint.get('val_loss_history', [])
    val_acc = checkpoint.get('val_acc_history', [])

    if not train_loss:
        print("No training history found in checkpoint")
        return

    epochs = range(1, len(train_loss) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    ax1.plot(epochs, train_loss, 'b-', label='Train Loss')
    ax1.plot(epochs, val_loss, 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy plot
    ax2.plot(epochs, train_acc, 'b-', label='Train Accuracy')
    ax2.plot(epochs, val_acc, 'r-', label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("Saved training history plot to training_history.png")
    plt.show()


if __name__ == '__main__':
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('-checkpoint', default='checkpoints/checkpoint_best.pt')
    args = parser.parse_args()
    plot_training_history(args.checkpoint)
