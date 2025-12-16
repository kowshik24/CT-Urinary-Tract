import os
import zipfile
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Mount Google Drive (for Google Colab)
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("✓ Google Drive mounted successfully!")
except:  
    print("Not running in Google Colab or Drive already mounted")

# Set random seeds for reproducibility
RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

# Configuration
class Config:
    # Paths
    PRETRAINED_WEIGHTS_URL = "https://drive.google.com/file/d/1RHt2GnuOYlc_gcoTETtBDSW73mFyRAtR/view?usp=sharing"
    PRETRAINED_WEIGHTS_PATH = "/content/RadImageNet_pytorch.zip"
    EXTRACTED_WEIGHTS_PATH = "/content/RadImageNet_pytorch"
    DATASET_PATH = "/content/drive/MyDrive/CT-Urinary-Tract"  # Update this if your path is different
    OUTPUT_DIR = "/content/outputs"
    
    # Model configuration
    MODEL_NAME = "densenet121"  # Options: 'resnet50', 'densenet121', 'inceptionv3'
    NUM_CLASSES = 5
    CLASS_NAMES = ['bladder_pathology', 'dilated_urinary_tract', 'normal', 'prostate_lesion', 'urolithiasis']
    
    # Training configuration
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 1e-5
    
    # Data split ratios (following RadImageNet paper)
    TRAIN_RATIO = 0.75
    VAL_RATIO = 0.10
    TEST_RATIO = 0.15
    
    # Device configuration
    DEVICE = torch.device('cuda' if torch. cuda.is_available() else 'cpu')
    NUM_WORKERS = 2  # Reduced for Colab stability

# Create output directories
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(Config.OUTPUT_DIR, 'checkpoints'), exist_ok=True)
os.makedirs(os. path.join(Config.OUTPUT_DIR, 'plots'), exist_ok=True)

# Verify dataset path
def verify_dataset_path():
    """Verify and possibly correct the dataset path"""
    print("\nVerifying dataset path...")
    print(f"Looking for dataset at:  {Config.DATASET_PATH}")
    
    if os.path.exists(Config. DATASET_PATH):
        print("✓ Dataset path exists!")
        contents = os.listdir(Config. DATASET_PATH)
        print(f"Contents: {contents}")
        return True
    else:
        print("✗ Dataset path does not exist!")
        print("\nSearching for CT-Urinary-Tract folder in Google Drive...")
        
        # Search in common locations
        search_paths = [
            "/content/drive/MyDrive/CT-Urinary-Tract",
            "/content/drive/MyDrive/Colab Notebooks/CT-Urinary-Tract",
            "/content/drive/My Drive/CT-Urinary-Tract",
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                print(f"✓ Found dataset at: {path}")
                Config.DATASET_PATH = path
                return True
        
        # If not found, list the MyDrive contents
        mydrive_path = "/content/drive/MyDrive"
        if os.path.exists(mydrive_path):
            print(f"\nContents of {mydrive_path}:")
            try:
                items = os.listdir(mydrive_path)
                for item in items[: 20]:  # Show first 20 items
                    item_path = os.path.join(mydrive_path, item)
                    if os.path. isdir(item_path):
                        print(f"📁 {item}")
                    else:
                        print(f"📄 {item}")
            except Exception as e:  
                print(f"Error listing directory: {e}")
        
        print("\n" + "="*80)
        print("MANUAL PATH CONFIGURATION NEEDED")
        print("="*80)
        print("Please update Config.DATASET_PATH with the correct path to your dataset")
        print("The dataset should contain these 5 folders:")
        for class_name in Config.CLASS_NAMES:
            print(f"  - {class_name}/")
        print("="*80)
        return False

# Download pretrained weights
def download_pretrained_weights():
    """Extract RadImageNet pretrained weights"""
    print("\nChecking RadImageNet pretrained weights...")
    
    if not os.path. exists(Config.PRETRAINED_WEIGHTS_PATH):
        print("="*80)
        print("PRETRAINED WEIGHTS NOT FOUND")
        print("="*80)
        print(f"Please upload 'RadImageNet_pytorch.zip' to:  {Config.PRETRAINED_WEIGHTS_PATH}")
        print("Or update Config.PRETRAINED_WEIGHTS_PATH to point to the correct location")
        print("="*80)
        return False
    else:
        print("✓ Pretrained weights file found!")
    
    # Extract the zip file
    if not os.path.exists(Config. EXTRACTED_WEIGHTS_PATH):
        print("Extracting pretrained weights...")
        try:
            with zipfile.ZipFile(Config.PRETRAINED_WEIGHTS_PATH, 'r') as zip_ref:
                zip_ref.extractall("/content/")
            print("✓ Extraction completed!")
        except Exception as e:  
            print(f"Error extracting weights: {e}")
            return False
    else: 
        print("✓ Pretrained weights already extracted!")
    
    # List contents
    if os.path.exists(Config. EXTRACTED_WEIGHTS_PATH):
        contents = os.listdir(Config. EXTRACTED_WEIGHTS_PATH)
        print(f"Available weight files: {contents}")
    
    return True

# Custom Dataset Class
class CTUrinaryTractDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self. labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}:  {e}")
            # Return a black image as fallback
            if self.transform:
                return self.transform(Image.new('RGB', (224, 224))), label
            return Image.new('RGB', (224, 224)), label

# Data preparation
def prepare_dataset():
    """Prepare dataset with train/val/test splits"""
    print("\nPreparing dataset...")
    print(f"Dataset path: {Config.DATASET_PATH}")
    
    image_paths = []
    labels = []
    class_to_idx = {class_name: idx for idx, class_name in enumerate(Config.CLASS_NAMES)}
    
    # Collect all image paths and labels
    for class_name in Config.CLASS_NAMES:  
        class_path = os.path.join(Config.DATASET_PATH, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠ Warning: {class_path} does not exist!")
            continue
        
        class_idx = class_to_idx[class_name]
        
        # Count images in this class
        class_images = []
        for img_name in os.listdir(class_path):
            if img_name.lower().endswith(('.png', '. jpg', '.jpeg', '.dcm', '.tif', '.tiff', '.bmp')):
                img_path = os.path.join(class_path, img_name)
                class_images.append(img_path)
                image_paths.append(img_path)
                labels.append(class_idx)
        
        print(f"  ✓ {class_name}:  {len(class_images)} images")
    
    print(f"\nTotal images found:  {len(image_paths)}")
    
    if len(image_paths) == 0:
        print("\n" + "="*80)
        print("ERROR: No images found!")
        print("="*80)
        print(f"Checked path: {Config.DATASET_PATH}")
        print("\nExpected structure:")
        print("  CT-Urinary-Tract/")
        for class_name in Config.CLASS_NAMES:
            print(f"    ├── {class_name}/")
            print(f"    │   ├── image1.jpg")
            print(f"    │   └── image2.jpg")
        print("="*80)
        return None
    
    # Class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print("\n📊 Class distribution:")
    for cls_idx, count in zip(unique, counts):
        percentage = (count / len(labels)) * 100
        print(f"  {Config.CLASS_NAMES[cls_idx]}: {count} ({percentage:.1f}%)")
    
    # Split dataset:  75% train, 10% val, 15% test
    # First split: 75% train, 25% temp (val+test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, 
        test_size=(1 - Config. TRAIN_RATIO),
        random_state=RANDOM_STATE,
        stratify=labels
    )
    
    # Second split: from 25% temp -> 10% val (40% of temp), 15% test (60% of temp)
    val_ratio_adjusted = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=(1 - val_ratio_adjusted),
        random_state=RANDOM_STATE,
        stratify=temp_labels
    )
    
    print(f"\n📂 Dataset splits:")
    print(f"  Training:    {len(train_paths):4d} images ({len(train_paths)/len(image_paths)*100:.1f}%)")
    print(f"  Validation: {len(val_paths):4d} images ({len(val_paths)/len(image_paths)*100:.1f}%)")
    print(f"  Test:       {len(test_paths):4d} images ({len(test_paths)/len(image_paths)*100:.1f}%)")
    
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels), class_to_idx

# Data transforms
def get_transforms():
    """Get data augmentation transforms"""
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config. IMG_SIZE)),
        transforms. RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms. ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms. Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms. Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_test_transform

# Model loading with RadImageNet pretrained weights
def load_model_with_radimagenet_weights(model_name, num_classes, weights_path):
    """Load model with RadImageNet pretrained weights"""
    print(f"\nLoading {model_name} with RadImageNet pretrained weights...")
    
    # Check if weights directory exists
    if not os.path.exists(weights_path):
        print(f"⚠ Warning:  Weights directory not found:  {weights_path}")
        print("Training from scratch (no pretrained weights)...")
    
    if model_name == 'resnet50':
        model = models.resnet50(weights=None)
        weight_file = os.path.join(weights_path, 'ResNet50.pt')
        
        if os.path.exists(weight_file):
            try:
                radimagenet_weights = torch.load(weight_file, map_location=Config.DEVICE)
                model. load_state_dict(radimagenet_weights, strict=False)
                print("✓ Loaded RadImageNet weights for ResNet50")
            except Exception as e:
                print(f"⚠ Error loading weights: {e}")
                print("Training from scratch...")
        else:
            print(f"⚠ Weight file not found: {weight_file}")
            print("Training from scratch...")
        
        # Replace final layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn. Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )
    
    elif model_name == 'densenet121':  
        model = models.densenet121(weights=None)
        weight_file = os.path.join(weights_path, 'DenseNet121.pt')
        
        if os. path.exists(weight_file):
            try:
                radimagenet_weights = torch.load(weight_file, map_location=Config.DEVICE)
                model.load_state_dict(radimagenet_weights, strict=False)
                print("✓ Loaded RadImageNet weights for DenseNet121")
            except Exception as e:  
                print(f"⚠ Error loading weights: {e}")
                print("Training from scratch...")
        else:
            print(f"⚠ Weight file not found: {weight_file}")
            print("Training from scratch...")
        
        # Replace final layer
        num_ftrs = model.classifier.in_features
        model.classifier = nn. Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )
    
    elif model_name == 'inceptionv3': 
        model = models.inception_v3(weights=None, aux_logits=True)
        weight_file = os.path.join(weights_path, 'InceptionV3.pt')
        
        if os.path.exists(weight_file):
            try:
                radimagenet_weights = torch.load(weight_file, map_location=Config.DEVICE)
                model.load_state_dict(radimagenet_weights, strict=False)
                print("✓ Loaded RadImageNet weights for InceptionV3")
            except Exception as e:
                print(f"⚠ Error loading weights: {e}")
                print("Training from scratch...")
        else:
            print(f"⚠ Weight file not found:  {weight_file}")
            print("Training from scratch...")
        
        # Replace final layers
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )
        if model.aux_logits:
            num_aux_ftrs = model.AuxLogits.fc.in_features
            model. AuxLogits.fc = nn.Linear(num_aux_ftrs, num_classes)
    
    else:
        raise ValueError(f"Model {model_name} not supported.  Choose from:  resnet50, densenet121, inceptionv3")
    
    return model

# Training function
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_corrects = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='Training')
    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer. zero_grad()
        
        # Forward pass
        if Config.MODEL_NAME == 'inceptionv3' and model.training:
            outputs, aux_outputs = model(inputs)
            loss1 = criterion(outputs, labels)
            loss2 = criterion(aux_outputs, labels)
            loss = loss1 + 0.4 * loss2
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(dataloader. dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc. item(), all_preds, all_labels

# Validation function
def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for inputs, labels in pbar:  
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch. max(outputs, 1)
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels. data)
            
            all_preds.extend(preds. cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            pbar.set_postfix({'loss':  f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item(), all_preds, all_labels, all_probs

# Training loop
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device):
    """Complete training loop"""
    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = 0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(num_epochs):
        print(f'\n📅 Epoch {epoch+1}/{num_epochs}')
        print('-' * 60)
        
        # Training phase
        train_loss, train_acc, _, _ = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validation phase
        val_loss, val_acc, _, _, _ = validate_epoch(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss']. append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f'\n📊 Results:')
        print(f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
        print(f'  Val Loss:    {val_loss:.4f} | Val Acc:   {val_acc:.4f}')
        print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save best model
        if val_loss < best_val_loss:  
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict':  model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(Config.OUTPUT_DIR, 'checkpoints', 'best_model.pth'))
            print(f'  ✓ Saved best model (Val Loss: {val_loss:. 4f}, Val Acc: {val_acc:.4f})')
    
    print(f'\n' + "="*80)
    print('TRAINING COMPLETED!')
    print("="*80)
    print(f'Best model from epoch {best_epoch}:')
    print(f'  Val Loss: {best_val_loss:.4f}')
    print(f'  Val Acc:   {best_val_acc:.4f}')
    
    return model, history

# Evaluation function
def evaluate_model(model, test_loader, device, class_names):
    """Comprehensive model evaluation"""
    print("\n" + "="*80)
    print("EVALUATING MODEL ON TEST SET")
    print("="*80)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels. cpu().numpy())
            all_probs.extend(probs. cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Multi-class AUC (one-vs-rest)
    try:
        auc_scores = {}
        for i, class_name in enumerate(class_names):
            binary_labels = (all_labels == i).astype(int)
            if len(np.unique(binary_labels)) > 1:  # Check if class exists in test set
                auc = roc_auc_score(binary_labels, all_probs[: , i])
                auc_scores[class_name] = auc
            else:
                auc_scores[class_name] = 0.0
        avg_auc = np.mean(list(auc_scores.values()))
    except Exception as e:
        print(f"Warning: Could not calculate AUC:  {e}")
        auc_scores = {class_name: 0.0 for class_name in class_names}
        avg_auc = 0.0
    
    # Classification report
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\n🎯 Test Results:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Average AUC: {avg_auc:.4f}")
    
    print(f"\n📈 Per-class AUC scores:")
    for class_name, auc in auc_scores.items():
        print(f"  {class_name: 25s}: {auc:.4f}")
    
    print(f"\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    return {
        'accuracy': accuracy,
        'avg_auc': avg_auc,
        'auc_scores': auc_scores,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }

# Plotting functions
def plot_training_history(history):
    """Plot training and validation metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'plots', 'training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Training history plot saved")

def plot_confusion_matrix(cm, class_names):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, annot_kws={'size': 12})
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'plots', 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix plot saved")

def plot_per_class_metrics(report, class_names):
    """Plot per-class precision, recall, and F1-score"""
    metrics = ['precision', 'recall', 'f1-score']
    data = {metric: [report[class_name][metric] for class_name in class_names] 
            for metric in metrics}
    
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, data[metric], width, label=metric. capitalize(), color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'plots', 'per_class_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Per-class metrics plot saved")

def plot_auc_scores(auc_scores):
    """Plot AUC scores per class"""
    classes = list(auc_scores. keys())
    scores = list(auc_scores.values())
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(classes, scores, color='skyblue', edgecolor='navy', alpha=0.7, linewidth=2)
    
    # Add value labels on bars
    for bar in bars:
        height = bar. get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.xlabel('Class', fontsize=12, fontweight='bold')
    plt.ylabel('AUC Score', fontsize=12, fontweight='bold')
    plt.title('Per-Class AUC Scores (One-vs-Rest)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1.0])
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, 'plots', 'auc_scores.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ AUC scores plot saved")

# Save results
def save_results(history, test_results):
    """Save all results to files"""
    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'training_history.csv'), index=False)
    print("✓ Training history saved to CSV")
    
    # Save test results
    results_dict = {
        'test_accuracy': float(test_results['accuracy']),
        'average_auc': float(test_results['avg_auc']),
        'per_class_auc': {k: float(v) for k, v in test_results['auc_scores'].items()},
        'classification_report': test_results['classification_report']
    }
    
    with open(os.path.join(Config.OUTPUT_DIR, 'test_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=4)
    print("✓ Test results saved to JSON")
    
    # Save confusion matrix
    cm_df = pd.DataFrame(test_results['confusion_matrix'], 
                         index=Config.CLASS_NAMES, 
                         columns=Config.CLASS_NAMES)
    cm_df.to_csv(os.path.join(Config.OUTPUT_DIR, 'confusion_matrix.csv'))
    print("✓ Confusion matrix saved to CSV")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'true_label': test_results['labels'],
        'predicted_label': test_results['predictions'],
        'true_class': [Config.CLASS_NAMES[i] for i in test_results['labels']],
        'predicted_class': [Config.CLASS_NAMES[i] for i in test_results['predictions']]
    })
    
    # Add probability columns
    for i, class_name in enumerate(Config. CLASS_NAMES):
        predictions_df[f'prob_{class_name}'] = test_results['probabilities'][:, i]
    
    predictions_df.to_csv(os.path.join(Config. OUTPUT_DIR, 'predictions. csv'), index=False)
    print("✓ Predictions saved to CSV")

# Main function
def main():
    print("\n" + "="*80)
    print(" CT URINARY TRACT CLASSIFICATION WITH RADIMAGENET")
    print("="*80)
    
    print(f"\n⚙️  Configuration:")
    print(f"  Model:           {Config.MODEL_NAME}")
    print(f"  Classes:        {Config.NUM_CLASSES}")
    print(f"  Image size:     {Config.IMG_SIZE}x{Config.IMG_SIZE}")
    print(f"  Batch size:     {Config. BATCH_SIZE}")
    print(f"  Epochs:         {Config.NUM_EPOCHS}")
    print(f"  Learning rate:  {Config.LEARNING_RATE}")
    print(f"  Device:         {Config.DEVICE}")
    print(f"  Random state:   {RANDOM_STATE}")
    
    # Step 1: Verify dataset path
    if not verify_dataset_path():
        return
    
    # Step 2: Check pretrained weights
    if not download_pretrained_weights():
        print("\n⚠️  Proceeding without pretrained weights (training from scratch)")
    
    # Step 3: Prepare dataset
    dataset_result = prepare_dataset()
    if dataset_result is None:
        return
    
    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels), class_to_idx = dataset_result
    
    # Step 4: Create data transforms and loaders
    train_transform, val_test_transform = get_transforms()
    
    train_dataset = CTUrinaryTractDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = CTUrinaryTractDataset(val_paths, val_labels, transform=val_test_transform)
    test_dataset = CTUrinaryTractDataset(test_paths, test_labels, transform=val_test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=Config. BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    print(f"\n📦 DataLoaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")
    
    # Step 5: Load model with RadImageNet weights
    model = load_model_with_radimagenet_weights(
        Config.MODEL_NAME, 
        Config.NUM_CLASSES, 
        Config. EXTRACTED_WEIGHTS_PATH
    )
    
    if model is None:
        print("❌ Failed to load model.  Exiting.")
        return
    
    model = model.to(Config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p. numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🧠 Model parameters:")
    print(f"  Total:       {total_params:,}")
    print(f"  Trainable:  {trainable_params:,}")
    
    # Step 6: Define loss function, optimizer, and scheduler
    # Class weights for imbalanced dataset
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights = torch.FloatTensor(class_weights).to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    # Fixed:  Removed verbose parameter
    scheduler = optim.lr_scheduler. ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    print(f"\n⚖️ Class weights:")
    for i, (class_name, weight) in enumerate(zip(Config.CLASS_NAMES, class_weights. cpu().numpy())):
        print(f"{class_name:<25s}: {weight:.4f}")
    
    # Step 7: Train model
    model, history = train_model(
        model, train_loader, val_loader, 
        criterion, optimizer, scheduler, 
        Config.NUM_EPOCHS, Config.DEVICE
    )
    
    # Step 8: Load best model for evaluation
    checkpoint = torch.load(os.path.join(Config.OUTPUT_DIR, 'checkpoints', 'best_model. pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\n✓ Loaded best model from epoch {checkpoint['epoch']+1}")
    
    # Step 9: Evaluate on test set
    test_results = evaluate_model(model, test_loader, Config.DEVICE, Config.CLASS_NAMES)
    
    # Step 10: Generate plots
    print(f"\n📊 Generating visualizations...")
    plot_training_history(history)
    plot_confusion_matrix(test_results['confusion_matrix'], Config.CLASS_NAMES)
    plot_per_class_metrics(test_results['classification_report'], Config.CLASS_NAMES)
    plot_auc_scores(test_results['auc_scores'])
    
    # Step 11: Save results
    print(f"\n💾 Saving results...")
    save_results(history, test_results)
    
    print("\n" + "="*80)
    print("✅ TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n🎯 Final Results:")
    print(f"  Test Accuracy:  {test_results['accuracy']:.4f} ({test_results['accuracy']*100:.2f}%)")
    print(f"  Average AUC:     {test_results['avg_auc']:.4f}")
    print(f"\n📁 All results saved to: {Config.OUTPUT_DIR}")
    print(f"  📄 training_history.csv")
    print(f"  📄 test_results.json")
    print(f"  📄 confusion_matrix.csv")
    print(f"  📄 predictions.csv")
    print(f"  📊 plots/")
    print(f"  💾 checkpoints/best_model.pth")
    print("="*80)

if __name__ == "__main__":
    main()