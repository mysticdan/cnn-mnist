# MNIST CNN Digit Classifier

A Convolutional Neural Network (CNN) built with JAX/Flax for MNIST digit classification, featuring a Streamlit web interface for interactive digit recognition.

## 🔥 Features

- **CNN Architecture**: Custom CNN with batch normalization, dropout, and data augmentation
- **Interactive Drawing**: Draw digits directly in your browser using Streamlit canvas
- **Local Training**: Train your own model with comprehensive data augmentation
- **Pre-trained Model**: Use our pre-trained model from Hugging Face Hub

## 🚀 Quick Start

### Option 1: Use Pre-trained Model (Recommended)

```bash
git clone https://github.com/mysticdan/cnn-mnist.git
cd cnn-mnist
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Option 2: Train Your Own Model

```bash
git clone https://github.com/mysticdan/cnn-mnist.git
cd cnn-mnist
pip install -r requirements.txt

# Train the model (takes ~10-15 minutes)
python train_mnist_model.py

# Run local prediction app
streamlit run local_train_predict.py
```

## 📋 Requirements

- Python 3.11+
- JAX 0.6.0
- Flax 0.10.4
- Streamlit 1.47.1
- OpenCV 4.11.0.86
- Other dependencies in `requirements.txt`

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 🏗️ Model Architecture

Our CNN model (`MnistCNN`) features:

- **Layer 1**: Conv2D (1→32 filters, 3×3) → BatchNorm → ReLU → AvgPool
- **Layer 2**: Conv2D (32→64 filters, 3×3) → BatchNorm → ReLU → AvgPool  
- **Dense Layers**: 3136 → 512 → 256 → 10 (with dropout)
- **Regularization**: Batch normalization, dropout (0.3), data augmentation

### Training Features
- **Data Augmentation**: Random rotation, shifting, brightness, contrast, noise
- **Optimizer**: AdamW with warmup cosine decay scheduler
- **Regularization**: Dropout and batch normalization
- **Training Time**: 20 epochs, achieves >99% test accuracy

## 📁 Project Structure

```
cnn-mnist/
├── mnist_cnn_model.py       # CNN model definition
├── train_mnist_model.py     # Training script with augmentation
├── local_train_predict.py   # Local prediction app
├── streamlit_app.py         # HF model prediction app
├── requirements.txt         # Dependencies
├── checkpoints/             # Saved model weights (after training)
└── README.md
```

## 🎯 Usage

### Training Your Model

```python
python train_mnist_model.py
```

This will:
- Download MNIST dataset
- Train CNN with data augmentation
- Save model to `checkpoints/mnist_cnn`
- Print training progress with accuracy metrics

### Local Prediction (Your Trained Model)

```python
streamlit run local_train_predict.py
```

### Pre-trained Model Prediction

```python
streamlit run streamlit_app.py
```

Both apps provide:
- Interactive drawing canvas
- Real-time digit prediction
- Confidence scores for all digits
- Image preprocessing visualization

## 🤖 Model Performance

- **Test Accuracy**: >99%
- **Model Size**: ~6.3MB
- **Inference Speed**: <100ms per prediction

## 🔗 Links

- **Live Demo**: [Hugging Face Space](https://huggingface.co/spaces/mysticdan/cnn-mnist)
- **Pre-trained Model**: [Hugging Face Model](https://huggingface.co/mysticdan/cnn-mnist)
