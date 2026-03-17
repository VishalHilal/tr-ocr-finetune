# TR-OCR: Handwritten Text Recognition Project

This project implements a handwritten text recognition system using Microsoft's TrOCR (Transformer-based OCR) model. The project fine-tunes the pre-trained TrOCR model on a custom dataset of handwritten names for improved accuracy on specific use cases.

## Project Overview

TR-OCR leverages the power of transformer architecture for optical character recognition, specifically designed for handwritten text. The project uses the `microsoft/trocr-base-handwritten` model as a base and fine-tunes it on a dataset of handwritten names.

## Project Structure

```
tr-ocr/
│
├── data/                           # Dataset files and metadata (excluded from git)
│   ├── train_v2/
│   │   └── train/                  # Training images directory
│   │
│   ├── validation_v2/
│   │   └── validation/             # Validation images directory
│   │
│   ├── test_v2/
│   │   └── test/                   # Test images directory
│   │
│   ├── written_name_train_v2.csv   # Training dataset metadata (330,963 entries)
│   ├── written_name_validation_v2.csv # Validation dataset metadata
│   └── written_name_test_v2.csv    # Test dataset metadata
│
│
├── models/
│   └── trocr_finetuned/            # Fine-tuned model saved here
│
├── training/                        # Training scripts and utilities
│   ├── dataset.py                  # Custom dataset loader
│   ├── train.py                    # Main training script
│   └── utils.py                    # Utility functions for metrics
│
├── inference/                      # Inference scripts
│   └── predict.py                  # Model inference script
│
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## How It Works

### 1. Dataset Structure
The project uses CSV files containing image filenames and corresponding text labels:
- **FILENAME**: Image filename (e.g., `TRAIN_00001.jpg`)
- **IDENTITY**: The text content of the handwritten image (e.g., `BALTHAZAR`)

### 2. Training Process (`training/train.py`)
- Loads the pre-trained Microsoft TrOCR model and processor
- Configures model parameters (token IDs, padding, etc.)
- Creates training and validation datasets using custom `OCRDataset` class
- Sets up training arguments (batch size, epochs, logging, etc.)
- Fine-tunes the model using the Hugging Face Trainer
- Saves the fine-tuned model to the `models/` directory

### 3. Dataset Class (`training/dataset.py`)
The `OCRDataset` class handles:
- Loading images from disk and converting to RGB
- Processing images using the TrOCR processor
- Tokenizing text labels with proper padding
- Handling padding tokens for loss computation (-100 for ignore)

### 4. Inference (`inference/predict.py`)
- Loads the fine-tuned model and processor
- Provides a `predict()` function for single image inference
- Handles GPU/CPU device allocation automatically
- Returns decoded text predictions

### 5. Metrics (`training/utils.py`)
- Computes Character Error Rate (CER) for model evaluation
- Handles special tokens and padding during metric calculation

## Key Features

- **Transfer Learning**: Uses pre-trained TrOCR model for better performance
- **Custom Dataset**: Supports custom handwritten name datasets
- **GPU Support**: Automatic CUDA detection and utilization
- **Evaluation**: Built-in CER (Character Error Rate) metrics
- **Flexible Inference**: Easy-to-use prediction interface

## Dependencies

Install all required packages using the requirements.txt file:

```bash
pip install -r requirements.txt
```

The main packages include:
- `torch==2.10.0` - PyTorch deep learning framework
- `transformers==5.3.0` - Hugging Face transformers library
- `pillow==12.1.1` - Image processing
- `pandas==3.0.1` - Data manipulation for CSV files
- `datasets==4.8.2` - Hugging Face datasets library (for metrics)
- `accelerate==1.13.0` - PyTorch acceleration utilities
- `evaluate==0.4.6` - Model evaluation utilities

## Usage

### Training
```bash
cd training
python train.py
```

### Inference
```bash
cd inference
python predict.py
```

Or use the predict function programmatically:
```python
from inference.predict import predict

result = predict("path/to/image.jpg")
print(result)
```

## Model Configuration

- **Base Model**: `microsoft/trocr-base-handwritten`
- **Batch Size**: 4 (train/eval)
- **Epochs**: 5
- **Max Target Length**: 128 tokens
- **Precision**: FP16 (if CUDA available)

## Dataset Information

The project uses a handwritten names dataset with:
- **Training Set**: 330,963 samples
- **Validation Set**: ~40,000 samples (estimated)
- **Test Set**: ~9,000 samples (estimated)

## Notes

- The image directories (`train_v2/`, `validation_v2/`, `test_v2/`) contain dataset structure information but actual images should be added separately
- The model saves to `../models/trocr_finetuned/` after training
- CER (Character Error Rate) is used as the primary evaluation metric
- The project supports both GPU and CPU inference
