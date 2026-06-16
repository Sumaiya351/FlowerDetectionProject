import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, MobileNet_V2_Weights
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import LambdaLR

# Step 1: Compute mean and std
def compute_dataset_stats(dataset_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    n_samples = 0

    print("Computing dataset statistics...")
    for images, _ in tqdm(loader):
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        n_samples += batch_samples

    mean /= n_samples
    std /= n_samples
    return mean.numpy(), std.numpy()

# Step 2: Data loaders
def get_data_loaders(dataset_path, mean, std):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    train_dataset = datasets.ImageFolder(root=f'{dataset_path}/train', transform=train_transform)
    val_dataset = datasets.ImageFolder(root=f'{dataset_path}/validation', transform=val_transform)
    test_dataset = datasets.ImageFolder(root=f'{dataset_path}/test', transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader, len(train_dataset.classes)

# Step 3: Normalization verification
def verify_normalization(loader, num_batches=10):
    mean_total = torch.zeros(3)
    std_total = torch.zeros(3)
    n_batches = 0

    print("Verifying normalization...")
    for i, (images, _) in enumerate(loader):
        if i >= num_batches:
            break
        mean_total += images.mean(dim=[0, 2, 3])
        std_total += images.std(dim=[0, 2, 3])
        n_batches += 1

    mean_total /= n_batches
    std_total /= n_batches
    print(f"Average mean over {n_batches} batches: {mean_total.numpy()}")
    print(f"Average std over {n_batches} batches: {std_total.numpy()}")

# Step 4: Model definition
class FlowerClassifier(nn.Module):
    def __init__(self, num_classes, model_name='mobilenet_v2'):
        super(FlowerClassifier, self).__init__()
        if model_name == 'resnet50':
            base = models.resnet50(weights=ResNet50_Weights.DEFAULT)
            self.frontend = nn.Sequential(*(list(base.children())[:-1]))
            self.backend = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(2048, num_classes)
            )
        elif model_name == 'mobilenet_v2':
            base = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
            self.frontend = base.features
            self.backend = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(1280, num_classes)
            )
        else:
            raise ValueError("Unsupported model name")

    def forward(self, x):
        features = self.frontend(x)
        output = self.backend(features)
        return output

# Step 4.5: Freezing/unfreezing
def freeze_model(model):
    for param in model.frontend.parameters():
        param.requires_grad = False

def unfreeze_model(model):
    for param in model.frontend.parameters():
        param.requires_grad = True

# Step 5: Training
def train_model(model, train_loader, val_loader, num_epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    freeze_model(model)  # Freeze base at start
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    # Warmup scheduler
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / 3))

    train_losses, train_accuracies, val_accuracies = [], [], []
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        if epoch == 10:
            print("🔓 Unfreezing base model for fine-tuning...")
            unfreeze_model(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        scheduler.step()

        train_acc = 100 * train_correct / train_total
        train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_flower_classifier.pth')
            print("✅ Saved best model")

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

    # === Plot Training Loss ===
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss', color='tab:red', marker='o')
    for i, v in enumerate(train_losses):
        plt.text(i + 1, v, f"{v:.4f}", ha='right', va='bottom', fontsize=8)
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_loss.png')
    plt.show()

    # === Plot Training Accuracy ===
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, num_epochs + 1), train_accuracies, label='Train Accuracy', color='tab:blue', marker='s')
    for i, v in enumerate(train_accuracies):
        plt.text(i + 1, v, f"{v:.1f}%", ha='left', va='bottom', fontsize=8)
    plt.title("Training Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_accuracy.png')
    plt.show()

    # === Plot Validation Accuracy ===
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, num_epochs + 1), val_accuracies, label='Validation Accuracy', color='tab:green', marker='^')
    for i, v in enumerate(val_accuracies):
        plt.text(i + 1, v, f"{v:.1f}%", ha='right', va='bottom', fontsize=8)
    plt.title("Validation Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('validation_accuracy.png')
    plt.show()


# Step 6: Testing
def test_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print(f"📊 Test Accuracy: {test_acc:.2f}%")
    return test_acc

# Main
if __name__ == "__main__":
    dataset_path = 'dataset_split'
    mean, std = compute_dataset_stats(f'{dataset_path}/train')
    print(f"Computed Mean: {mean}")
    print(f"Computed Std: {std}")

    train_loader, val_loader, test_loader, num_classes = get_data_loaders(dataset_path, mean, std)
    verify_normalization(train_loader)

    model = FlowerClassifier(num_classes=num_classes, model_name='mobilenet_v2')

    model_path = 'best_flower_classifier.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("🔁 Loaded existing trained model from checkpoint.")

    train_model(model, train_loader, val_loader, num_epochs=10)
    model.load_state_dict(torch.load('best_flower_classifier.pth'))
    test_model(model, test_loader)
