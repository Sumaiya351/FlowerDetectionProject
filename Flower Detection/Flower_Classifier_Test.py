import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V2_Weights
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Model definition
class FlowerClassifier(nn.Module):
    def __init__(self, num_classes):
        super(FlowerClassifier, self).__init__()
        base = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.frontend = base.features
        self.backend = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        features = self.frontend(x)
        return self.backend(features)

# Load test data
def get_test_loader(dataset_path, mean, std):
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    test_dataset = datasets.ImageFolder(root=f'{dataset_path}/test', transform=val_transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)
    return test_loader, test_dataset.classes

# Evaluation
def evaluate_model_metrics(model, test_loader, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    y_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    # Classification report
    print("🔍 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    # ROC-AUC (One-vs-Rest)
    y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    y_probs = np.array(y_probs)

    if y_true_bin.shape[1] == 1:
        roc_auc = roc_auc_score(y_true_bin, y_probs[:, 1])
        print(f"📈 ROC-AUC Score: {roc_auc:.4f}")
    else:
        roc_auc = roc_auc_score(y_true_bin, y_probs, multi_class='ovr')
        print(f"📈 Macro-Averaged ROC-AUC Score: {roc_auc:.4f}")

        # ROC curve per class
        fpr = dict()
        tpr = dict()
        roc_auc_individual = dict()
        for i in range(len(class_names)):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_auc_individual[i] = auc(fpr[i], tpr[i])

        plt.figure(figsize=(10, 8))
        for i in range(len(class_names)):
            plt.plot(fpr[i], tpr[i], label=f"{class_names[i]} (AUC = {roc_auc_individual[i]:.2f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves for Each Class")
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig("roc_auc_curves.png")
        plt.show()

# Main
if __name__ == "__main__":
    dataset_path = 'dataset_split'

    # Use the same normalization values used during training
    mean = [0.5038052, 0.48303676, 0.40559784]
    std = [0.24199192, 0.220128, 0.25687754]

    test_loader, class_names = get_test_loader(dataset_path, mean, std)

    model = FlowerClassifier(num_classes=len(class_names))
    model.load_state_dict(torch.load("best_flower_classifier.pth", map_location="cpu"))

    print("✅ Model loaded. Starting evaluation...")
    evaluate_model_metrics(model, test_loader, class_names)
