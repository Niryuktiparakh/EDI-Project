# Baby Disease Detection - Multi-Modal Deep Learning Project

A deep learning project to detect diseases in babies using audio, video, and images through multi-modal fusion.

## 🎯 Project Overview

This project implements a multi-modal neural network that combines:
- **Images**: Visual features using ResNet18
- **Audio**: Mel-spectrogram features using CNN
- **Video**: Temporal features using frame-based ResNet18 with temporal pooling

The model can detect three classes: `jaundice`, `normal`, and `rash`.

## 📁 Project Structure

```
EDI/
├── data/
│   ├── images/          # Image dataset (train/val/test splits)
│   ├── audio/           # Audio dataset (train/val/test splits) - **NEEDS DATA**
│   └── video/           # Video dataset (train/val/test splits) - **OPTIONAL**
├── baby_screening_baselines.py  # Main training script with models
├── evaluate.py          # Evaluation script
├── prepare_njn.py       # Dataset preparation utility
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data

Your data should be organized as:
```
data/
├── images/
│   ├── train/
│   │   ├── jaundice/
│   │   ├── normal/
│   │   └── rash/
│   ├── val/
│   └── test/
├── audio/  (same structure)
└── video/  (same structure, optional)
```

**Important**: 
- Audio and video files should have the **same filename** (without extension) as their corresponding image for proper pairing
- Example: `jaundice_001.jpg`, `jaundice_001.wav`, `jaundice_001.mp4`

### 3. Train the Model

**Without video:**
```bash
python baby_screening_baselines.py --data_dir data --num_classes 3 --epochs 10 --batch_size 8
```

**With video:**
```bash
python baby_screening_baselines.py --data_dir data --num_classes 3 --epochs 10 --batch_size 8 --use_video
```

**Full options:**
```bash
python baby_screening_baselines.py \
    --data_dir data \
    --num_classes 3 \
    --epochs 20 \
    --batch_size 16 \
    --lr 0.001 \
    --save_dir checkpoints \
    --use_video
```

### 4. Evaluate the Model

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split test
```

## 📊 Current Status

### ✅ What's Working:
- ✅ Image dataset structure (well-organized)
- ✅ Multi-modal model architecture (image + audio + video)
- ✅ Training script with validation loop
- ✅ Model checkpointing
- ✅ Evaluation script with metrics
- ✅ Data augmentation
- ✅ Proper sample pairing by filename

### ⚠️ What Needs Attention:

1. **Audio Data**: Audio directories exist but are **EMPTY**
   - Need to add `.wav` files to `data/audio/train/`, `data/audio/val/`, `data/audio/test/`
   - Files should match image filenames (e.g., `jaundice_001.wav` pairs with `jaundice_001.jpg`)

2. **Video Data**: Video processing is implemented but **OPTIONAL**
   - If you have video files, organize them in `data/video/train/val/test/`
   - Use `--use_video` flag when training
   - Model will use dummy video tensors if files are missing

3. **Data Imbalance**: 
   - Rash class has very few samples (9 train, 1 val, 2 test)
   - Consider data augmentation or collecting more data

## 🔧 Features

### Model Architecture
- **Image Branch**: ResNet18 (pretrained) → 128-dim features
- **Audio Branch**: CNN on mel-spectrograms → 128-dim features  
- **Video Branch**: ResNet18 per frame + temporal pooling → 128-dim features
- **Fusion**: Concatenate features → Fully connected → Classification

### Training Features
- Data augmentation (random crop, flip, color jitter)
- Validation loop with accuracy tracking
- Learning rate scheduling
- Model checkpointing (best model + periodic saves)
- Progress logging

### Evaluation Features
- Accuracy metrics
- Classification report (precision, recall, F1-score)
- Confusion matrix

## 📝 Usage Examples

### Training with images only (audio/video will be dummy tensors):
```bash
python baby_screening_baselines.py --data_dir data --num_classes 3 --epochs 10
```

### Training with all modalities:
```bash
python baby_screening_baselines.py --data_dir data --num_classes 3 --epochs 10 --use_video
```

### Evaluate on test set:
```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split test
```

### Evaluate on validation set:
```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split val
```

## 🐛 Troubleshooting

1. **"No audio files found"**: The model will use dummy audio tensors. This is fine if you only have images.

2. **"CUDA out of memory"**: Reduce `--batch_size` (try 4 or 2)

3. **"Video loading errors"**: If video files are corrupted, the model will use dummy video tensors. Check your video files.

4. **Data pairing issues**: Ensure audio/video filenames match image filenames (without extension)

## 📈 Next Steps

1. **Add audio data**: Collect or generate audio files matching your image filenames
2. **Add video data** (optional): If available, organize video files
3. **Hyperparameter tuning**: Experiment with learning rates, batch sizes, model architectures
4. **Data augmentation**: Add more augmentation techniques
5. **Class balancing**: Address the imbalance in rash class samples

## 📄 License

[Add your license here]

## 👥 Contributors

[Add contributors here]

