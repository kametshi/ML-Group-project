# Emotion Recognition System

## Project Overview

This project focuses on facial emotion recognition using deep learning techniques. The system analyzes a facial image and predicts one of seven emotional states:

* Happy
* Sad
* Surprise
* Fear
* Anger
* Disgust
* Neutral

The project combines a trained MobileNetV2 model with a FastAPI backend and a React frontend, allowing users to upload an image and receive an emotion prediction.


## Objective

The objective of this project is to develop a practical image classification system capable of recognizing facial emotions from photographs.

This project belongs to the field of **Computer Vision**, specifically **Image Classification**.


## Dataset

The model was trained using the **RAF-DB (Real-world Affective Faces Database)** dataset.

RAF-DB contains labeled facial images representing different emotional expressions and is commonly used for emotion recognition research.


## Methodology

### Model

We used **MobileNetV2**, a convolutional neural network designed for image classification tasks.

### Preprocessing

Before prediction, each image is:

* Converted to RGB format
* Resized to 224 × 224 pixels
* Normalized using ImageNet statistics

### Prediction Process

```text
Input Image
     ↓
Preprocessing
     ↓
MobileNetV2
     ↓
Softmax
     ↓
Emotion Prediction
```


## Technologies Used

### Machine Learning

* Python
* PyTorch
* Torchvision

### Backend

* FastAPI
* Uvicorn

### Frontend

* React
* Vite
* CSS


## Results

The trained model achieved the following results on the RAF-DB test set:

| Metric            | Score  |
| ----------------- | ------ |
| Accuracy          | 72.75% |
| Weighted F1 Score | 73.67% |
| Macro F1 Score    | 64.72% |

The model was successfully integrated into a web application and can perform real-time predictions through the user interface.


## Team Responsibilities

### Student 1 — Machine Learning

Responsible for:

* Dataset preparation
* Data preprocessing
* Model training
* Model evaluation
* Performance analysis
* Exporting trained model weights

Deliverables:

* Trained model (`best_model.pth`)
* Label mapping (`labels.json`)
* Evaluation results

### Student 2 — Application Development

Responsible for:

* FastAPI backend development
* Model integration
* Prediction API implementation
* React frontend development
* Frontend-backend integration
* Application testing
* Project documentation

Deliverables:

* Backend API
* Frontend application
* Complete working system

## Running the Project

### Backend

```bash
cd backend
pip install -r req.txt
uvicorn main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```


## Conclusion

This project demonstrates a complete machine learning workflow, including dataset preparation, model training, evaluation, backend development, and frontend integration. The final system provides an accessible way to perform facial emotion recognition through a web interface.
