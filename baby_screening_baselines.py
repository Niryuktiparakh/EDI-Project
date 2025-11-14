import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
import torchaudio
from torchvision.io import read_video
import json
from pathlib import Path

# -----------------
# Audio Dataset
# -----------------
class AudioDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        for cls in self.classes:
            cls_folder = os.path.join(root_dir, cls)
            for file in os.listdir(cls_folder):
                if file.endswith(".wav"):
                    self.samples.append((os.path.join(cls_folder, file), self.class_to_idx[cls]))

        self.transform = transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        waveform, sr = torchaudio.load(file_path)
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

        mel = self.mel_transform(waveform).squeeze(0)  # (64, time)
        if self.transform:
            mel = self.transform(mel)

        return mel.unsqueeze(0), label  # Add channel dim


# -----------------
# Video Dataset
# -----------------
class VideoDataset(Dataset):
    def __init__(self, root_dir, transform=None, num_frames=16):
        self.root_dir = root_dir
        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.num_frames = num_frames
        self.transform = transform

        for cls in self.classes:
            cls_folder = os.path.join(root_dir, cls)
            for file in os.listdir(cls_folder):
                if file.endswith((".mp4", ".avi", ".mov")):
                    self.samples.append((os.path.join(cls_folder, file), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        try:
            video, audio, info = read_video(file_path, output_format="TCHW")
            # Sample num_frames evenly from video
            if video.shape[0] > self.num_frames:
                indices = torch.linspace(0, video.shape[0] - 1, self.num_frames).long()
                video = video[indices]
            elif video.shape[0] < self.num_frames:
                # Pad with last frame
                padding = video[-1:].repeat(self.num_frames - video.shape[0], 1, 1, 1)
                video = torch.cat([video, padding], dim=0)
            
            # Resize frames to (224, 224) and normalize
            video = torch.nn.functional.interpolate(video, size=(224, 224), mode='bilinear', align_corners=False)
            video = video / 255.0  # Normalize to [0, 1]
            
            if self.transform:
                video = self.transform(video)
            
            return video, label
        except Exception as e:
            print(f"Error loading video {file_path}: {e}")
            # Return dummy video
            dummy = torch.zeros(self.num_frames, 3, 224, 224)
            return dummy, label


# -----------------
# Multi-Modal Dataset (Pairs image, audio, video by sample ID)
# -----------------
class MultiModalDataset(Dataset):
    def __init__(self, base_dir, split='train', img_transform=None, audio_transform=None, video_transform=None):
        self.base_dir = base_dir
        self.split = split
        self.img_transform = img_transform
        self.audio_transform = audio_transform
        self.video_transform = video_transform
        
        # Load image dataset to get structure
        img_dir = os.path.join(base_dir, 'images', split)
        self.img_dataset = datasets.ImageFolder(img_dir, transform=None)
        self.classes = self.img_dataset.classes
        self.class_to_idx = self.img_dataset.class_to_idx
        
        # Build sample mapping by filename (without extension)
        self.samples = []
        for img_path, label in self.img_dataset.samples:
            img_name = Path(img_path).stem  # filename without extension
            
            # Find corresponding audio and video files
            audio_path = None
            video_path = None
            
            # Check audio
            audio_dir = os.path.join(base_dir, 'audio', split, self.classes[label])
            if os.path.exists(audio_dir):
                for f in os.listdir(audio_dir):
                    if Path(f).stem == img_name and f.endswith('.wav'):
                        audio_path = os.path.join(audio_dir, f)
                        break
            
            # Check video
            video_dir = os.path.join(base_dir, 'video', split, self.classes[label])
            if os.path.exists(video_dir):
                for f in os.listdir(video_dir):
                    if Path(f).stem == img_name and f.endswith(('.mp4', '.avi', '.mov')):
                        video_path = os.path.join(video_dir, f)
                        break
            
            self.samples.append({
                'image': img_path,
                'audio': audio_path,
                'video': video_path,
                'label': label
            })
        
        # Audio processing
        self.mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64)
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        from PIL import Image
        img = Image.open(sample['image']).convert('RGB')
        if self.img_transform:
            img = self.img_transform(img)
        
        # Load audio (or create dummy)
        if sample['audio'] and os.path.exists(sample['audio']):
            waveform, sr = torchaudio.load(sample['audio'])
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
            audio = self.mel_transform(waveform).squeeze(0)
            if self.audio_transform:
                audio = self.audio_transform(audio)
            audio = audio.unsqueeze(0)
        else:
            # Dummy audio (64 mel bins, 100 time frames)
            audio = torch.zeros(1, 64, 100)
        
        # Load video (or create dummy)
        if sample['video'] and os.path.exists(sample['video']):
            try:
                video, _, _ = read_video(sample['video'], output_format="TCHW")
                if video.shape[0] > 16:
                    indices = torch.linspace(0, video.shape[0] - 1, 16).long()
                    video = video[indices]
                elif video.shape[0] < 16:
                    padding = video[-1:].repeat(16 - video.shape[0], 1, 1, 1)
                    video = torch.cat([video, padding], dim=0)
                video = torch.nn.functional.interpolate(video, size=(224, 224), mode='bilinear', align_corners=False)
                video = video / 255.0
            except:
                video = torch.zeros(16, 3, 224, 224)
        else:
            video = torch.zeros(16, 3, 224, 224)
        
        return {
            'image': img,
            'audio': audio,
            'video': video,
            'label': sample['label']
        }


# -----------------
# Multi-Modal Model
# -----------------
class MultiModalNet(nn.Module):
    def __init__(self, num_classes, use_video=True):
        super(MultiModalNet, self).__init__()
        self.use_video = use_video

        # Image model (ResNet18 backbone)
        self.image_model = models.resnet18(pretrained=True)
        self.image_model.fc = nn.Linear(self.image_model.fc.in_features, 128)

        # Audio model (simple CNN)
        self.audio_model = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 128)
        )
        
        # Video model (3D CNN or frame-based)
        if use_video:
            # Use ResNet18 per frame, then temporal pooling
            self.video_backbone = models.resnet18(pretrained=True)
            self.video_backbone.fc = nn.Linear(self.video_backbone.fc.in_features, 128)
            self.video_temporal = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 128)
            )
            fusion_dim = 128 + 128 + 128  # image + audio + video
        else:
            fusion_dim = 128 + 128  # image + audio

        # Fusion
        self.fc = nn.Linear(fusion_dim, num_classes)

    def forward(self, image, audio, video=None):
        img_feat = self.image_model(image)
        audio_feat = self.audio_model(audio)
        
        features = [img_feat, audio_feat]
        
        if self.use_video and video is not None:
            # Process each frame
            B, T, C, H, W = video.shape
            video = video.view(B * T, C, H, W)
            video_feat = self.video_backbone(video)  # (B*T, 128)
            video_feat = video_feat.view(B, T, 128)
            # Temporal pooling (mean)
            video_feat = video_feat.mean(dim=1)  # (B, 128)
            video_feat = self.video_temporal(video_feat)
            features.append(video_feat)
        
        combined = torch.cat(features, dim=1)
        out = self.fc(combined)
        return out


# -----------------
# Training Script
# -----------------
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch in dataloader:
        images = batch['image'].to(device)
        audios = batch['audio'].to(device)
        videos = batch['video'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images, audios, videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            audios = batch['audio'].to(device)
            videos = batch['video'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, audios, videos)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multi-modal baby disease detection model")
    parser.add_argument("--data_dir", type=str, default="data", help="Base directory containing images/audio/video folders")
    parser.add_argument("--num_classes", type=int, default=3, help="Number of classes")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--use_video", action="store_true", help="Use video modality (if available)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Data transforms with augmentation for training
    train_img_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    print("Loading datasets...")
    train_dataset = MultiModalDataset(
        args.data_dir, 
        split='train', 
        img_transform=train_img_transform
    )
    val_dataset = MultiModalDataset(
        args.data_dir, 
        split='val', 
        img_transform=val_img_transform
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Classes: {train_dataset.classes}")

    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # Model
    model = MultiModalNet(num_classes=args.num_classes, use_video=args.use_video).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    # Training loop
    best_val_acc = 0.0
    
    print("\nStarting training...")
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{args.epochs}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }
            torch.save(checkpoint, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  ✓ Saved best model (Val Acc: {val_acc:.2f}%)")
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }
            torch.save(checkpoint, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
