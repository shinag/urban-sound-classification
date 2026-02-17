# Urban Sound Classification

End-to-end machine learning and deep learning pipeline for environmental sound recognition using the UrbanSound8K dataset.

The project compares classical ML models, neural networks, and CNN-based audio models under a unified feature extraction framework.

---

## Problem

Urban environments contain diverse sound events such as sirens, drilling, dog barks, and engine noise.  
Automatically identifying these sounds enables smart city noise monitoring, surveillance assistance, and acoustic analytics.

---

## Features

- Modular audio preprocessing and feature extraction pipeline
- Handcrafted acoustic features (MFCC, chroma, spectral, ZCR, RMS)
- Classical ML models (Logistic Regression, SVM, Random Forest)
- Neural network (MLP)
- 1D CNN on MFCC sequences
- 2D CNN on Mel Spectrograms
- Hyperparameter tuning using Optuna
- Fold-based evaluation using macro-F1

---

## Project Structure

```
urban-sound-classifier/
│
├── src/                 # training and feature modules
│   ├── data_loader.py
│   ├── features.py
│   ├── train_classical.py
│   ├── train_mlp.py
│   ├── train_cnn1d.py
│   ├── train_cnn2d.py
│   └── train_autogluon.py
│
├── notebooks/           # EDA notebook
│   └── eda.ipynb
│
├── data/                # dataset instructions only
│   └── README.md
│
├── run.py               # main entry point
├── requirements.txt
└── README.md
```

---

## Setup

Create environment and install dependencies:

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

---

## Dataset

Download UrbanSound8K:

https://urbansounddataset.weebly.com/urbansound8k.html

Unzip into:
data/UrbanSound8K/

---

## Running the Project

Make sure you are inside the project root and the virtual environment is activated.

source venv/bin/activate

---

### Quick Demo (Recommended)

Runs on a small subset (~300 audio files) and finishes in under a minute.

python run.py

This trains the default Random Forest baseline model.

---

### Full Training

Runs on the entire dataset (~8732 files). This can take several minutes.

python run.py --mode full

---

## Run Specific Models

You can choose which model to train using the `--model` flag.

All commands below default to quick mode unless `--mode full` is added.

---

### 1. Random Forest (Baseline)

Fast and reliable classical ML baseline.

python run.py --model rf

---

### 2. Support Vector Machine

python run.py --model svm

---

### 3. Logistic Regression

python run.py --model lr

---

### 4. MLP Neural Network

Requires TensorFlow installed.
pip install tensorflow
python run.py --model mlp

---

### 5. 1D CNN (MFCC sequence model)

Requires PyTorch.

pip install torch torchaudio
python run.py --model cnn1d

---

### 6. 2D CNN (Mel Spectrogram model — Best Performing)

Requires PyTorch.

pip install torch torchaudio
python run.py --model cnn2d

---

### 7. AutoML (AutoGluon)

Heavy dependency — recommended to run on Linux or Google Colab.


pip install autogluon
python run.py --model autogluon

---

## Example

Run full dataset using the best CNN model:
python run.py --model cnn2d --mode full

---

## Results

Best performing model: 2D CNN on Mel Spectrograms  
Achieved approximately 97% classification accuracy with fold-based evaluation.

---

## Tech Stack

Python  
Librosa  
Scikit-learn  
PyTorch / TensorFlow  
Optuna  

---

## AutoML Note

AutoGluon training may hang on macOS due to multiprocessing limitations.
The code is included for completeness and runs correctly on Linux or Colab.


## Author

Shini Agarwal



