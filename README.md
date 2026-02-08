# Plant Classification and Disease Recognition

This project presents a **two-stage computer vision system** for plant analysis.  
The system first classifies plant types using a **Convolutional Neural Network (CNN)**, then performs **plant disease recognition** using a **Siamese Network** based on **one/few-shot learning**.

The project aims to provide an efficient and scalable solution for plant health monitoring using deep learning techniques.

---

## 🚀 Project Overview

- **Domain**: Computer Vision & Deep Learning
- **Task**: Plant Classification and Disease Recognition
- **Stage 1**: Plant Classification using CNN
- **Stage 2**: Disease Recognition using Siamese Network
- **Frameworks**: TensorFlow / Keras
- **Language**: Python

---

## 🧠 System Pipeline

Input Plant Image
↓
Stage 1: CNN-based Plant Classification
↓
Stage 2: Siamese Network Disease Recognition
↓
Final Prediction (Plant Type + Disease)
---

## 🌱 Stage 1: Plant Classification (CNN)

### 📂 Dataset Preparation

- Dataset organized into **Train** and **Validation** folders
- Each folder contains subfolders representing different plant classes
- Subclasses (different diseases) are mapped to their corresponding main plant type  
  (e.g., all apple diseases → Apple class)

---

### 🖼 Image Preprocessing

- All images resized to **150 × 150 pixels**
- Pixel values normalized to **[0, 1]** by dividing by 255
- Data augmentation applied to training set:
  - Horizontal flipping
  - Rotation
  - Zooming

---

### 🧠 CNN Architecture

The CNN model was built using a **Sequential architecture** consisting of:

- **Conv2D (32 filters, 3×3 kernel) + ReLU**
- **MaxPooling2D (2×2)**
- **Conv2D (64 filters, 3×3 kernel) + ReLU**
- **MaxPooling2D (2×2)**
- **Conv2D (128 filters, 3×3 kernel) + ReLU**
- **MaxPooling2D (2×2)**
- **Flatten Layer**
- **Dense Layer (128 units) + ReLU**
- **Output Layer (9 units) + Softmax**

**Total Parameters**: ~4.8 million

---

### ⚙️ Training Configuration

- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Metric**: Accuracy
- **Epochs**: 10

---

### 📈 Classification Results

#### Accuracy Summary:
- **Training Accuracy**: 92.5%
- **Validation Accuracy**: 89.7%
- **Testing Accuracy**: 87.3%
- **Accuracy on test images**: **94.44%**

These results indicate strong generalization performance of the CNN model.

---

## 🍃 Stage 2: Disease Recognition (Siamese Network)

### 🔗 Siamese Network Concept

The second stage focuses on **disease recognition** using a **Siamese Network** designed for **one-shot and few-shot learning** scenarios.

A Siamese network consists of **two identical neural networks with shared weights** that learn to measure similarity between images.

---

### 🧠 Siamese Architecture Components

1. Twin Networks (shared weights)
2. Input Layer
3. Feature Extraction Layer
4. Embedding (Representation) Layer
5. Distance Metric Layer
6. Output Layer
7. Loss Function (Triplet Loss)

---

### 📌 Triplet Loss Strategy

Each training sample consists of:
- **Anchor**: Image of a plant
- **Positive**: Image of the same plant/disease
- **Negative**: Image of a different plant/disease

This allows the model to learn discriminative embeddings even with limited data.

---

### 📊 Disease Recognition Results

- **Training Accuracy**: 57.65%
- **Validation Accuracy**: 53.94%

Although lower than the CNN classification stage, these results are expected in **one/few-shot learning** settings with limited samples.

---

## 🛠 Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib
- CNN & Siamese Deep Learning Architectures

---

## 🎯 Applications

- Smart agriculture systems
- Automated plant disease detection
- Precision farming
- Agricultural decision support systems

---

## 📌 Future Improvements

- Use larger and more diverse datasets
- Apply transfer learning with pretrained CNN backbones
- Improve Siamese network accuracy with better embeddings
- Deploy the system as a web or mobile application
- Integrate real-time image capture

---

## 📜 License

This project is intended for **educational and academic purposes**.
