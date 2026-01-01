# CNN-LSTM Hybrid Model for ArXiv Paper Classification

A hybrid deep learning model combining Convolutional Neural Networks (CNN) and Long Short-Term Memory networks (LSTM) with attention mechanisms to classify arXiv papers into research categories.

## 📋 Overview

This project implements a sophisticated text classification system that categorizes arXiv research papers into three computer science domains:

- **cs.AI-LG** - Artificial Intelligence & Machine Learning
- **cs.CL** - Computational Linguistics (Natural Language Processing)
- **cs.CV** - Computer Vision

The model leverages both the **title** and **abstract** of each paper, using different neural network architectures optimized for each input type.

## 🏗️ Architecture

The hybrid model consists of two parallel branches that are fused together:

### Title Branch (LSTM + Self-Attention)
- Bidirectional LSTM (2 layers, 128 hidden units)
- Multi-head Self-Attention (4 heads)
- Captures sequential dependencies in paper titles

### Abstract Branch (CNN + Global Attention)
- Multi-scale CNN blocks with kernel sizes [3, 4, 5]
- Residual connections and batch normalization
- Global Attention mechanism (4 heads)
- Extracts local and global features from abstracts

### Fusion Layer
- Gated fusion mechanism combining both branches
- Layer normalization for stable training
- Classification head with dropout regularization

```
Input: Title + Abstract
         │
    ┌────┴────┐
    │         │
 [Title]   [Abstract]
    │         │
 Embedding  Embedding
    │         │
 BiLSTM     Multi-scale CNN
    │         │
Self-Attn   Global-Attn
    │         │
    └────┬────┘
         │
    Gated Fusion
         │
    Classifier
         │
    Output: Class
```

## ✨ Features

- **Pre-trained GloVe Embeddings**: Uses 300-dimensional GloVe word vectors
- **Data Augmentation**: Implements synonym replacement, random swap, and random deletion
- **Custom Vocabulary**: Builds vocabulary with minimum frequency filtering
- **Class Weighting**: Handles class imbalance with weighted cross-entropy loss
- **Label Smoothing**: Reduces overconfidence with 0.1 smoothing factor
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Learning Rate Scheduling**: ReduceLROnPlateau for adaptive learning

## 📦 Requirements

```
torch
scikit-learn
pandas
numpy
matplotlib
seaborn
tqdm
```

Install dependencies:
```bash
pip install torch scikit-learn pandas matplotlib seaborn tqdm
```

## 📊 Dataset

The model is trained on arXiv papers with the following structure:

| Column | Description |
|--------|-------------|
| `title` | Paper title |
| `abstract` | Paper abstract |
| `category` | Paper category |

**Note**: The original dataset contains four categories (cs.AI, cs.LG, cs.CL, cs.CV). Categories cs.AI and cs.LG are merged into a single cs.AI-LG category during preprocessing.

### Data Split
- **Training**: 70%
- **Validation**: 15%
- **Test**: 15%

## ⚙️ Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 64 |
| Epochs | 30 (with early stopping) |
| Learning Rate | 0.001 |
| Dropout | 0.6 |
| Max Title Length | 30 tokens |
| Max Abstract Length | 300 tokens |
| Embedding Dimension | 300 |
| LSTM Hidden Size | 128 |
| LSTM Layers | 2 |
| CNN Channels | 128 |
| Attention Heads | 4 |

## 🚀 Usage

### Running on Google Colab

1. Open `CNNLSTM.ipynb` in Google Colab
2. Mount your Google Drive
3. Upload the following files to your Drive:
   - `arxiv_papers_raw.csv` - Dataset
   - `glove.6B.300d.txt` - GloVe embeddings
4. Update `DATA_DIR` variable in cell 2 to point to your files (e.g., `'/content/drive/MyDrive/ArXiv_Project'`)
5. Run all cells

### Training

The notebook handles the complete pipeline:
1. Data loading and preprocessing
2. Vocabulary building
3. GloVe embeddings loading
4. Model training with validation
5. Evaluation on test set

## 📈 Results

### Test Accuracy: 70.28%

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| **cs.AI-LG** | 0.85 | 0.57 | 0.68 | 900 |
| **cs.CL** | 0.59 | 0.83 | 0.69 | 450 |
| **cs.CV** | 0.67 | 0.85 | 0.75 | 450 |
| **Weighted Avg** | **0.74** | **0.70** | **0.70** | **1800** |

### Key Observations
- High precision for cs.AI-LG (0.85) indicates reliable identification
- Strong recall for cs.CL (0.83) and cs.CV (0.85) shows good coverage
- The model achieves balanced performance across all categories

## 📁 Project Structure

```
CNNLSTM/
├── CNNLSTM.ipynb    # Main Jupyter notebook with complete implementation
└── README.md        # This file
```

## 🔧 Model Components

### Vocabulary Class
Handles text tokenization and encoding with minimum frequency filtering.

### ArxivDataset Class
PyTorch Dataset implementation with optional data augmentation.

### SelfAttention Module
Multi-head self-attention for title representation.

### GlobalAttention Module
Global attention mechanism for abstract features.

### CNNBlock Module
Residual CNN block with batch normalization.

### HybridModel
Complete model combining all components with gated fusion.

## 📝 License

This project is open source and available for academic and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📚 References

- [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/)
- [arXiv Dataset](https://arxiv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
