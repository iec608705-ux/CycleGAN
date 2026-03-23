# CycleGAN Image-to-Image Translation

This project implements an unpaired image-to-image translation model using CycleGAN.  
It learns to translate images between two domains without requiring paired data.

---

## 🚀 Features

- Unpaired image translation (e.g., Horse ↔ Zebra)
- Cycle consistency learning
- Identity preservation
- GAN-based adversarial training
- Supports training and inference
- Optional Streamlit-based inference UI

---

## 📂 Project Structure

CycleGAN/
│
├── datasets/              # Dataset scripts (no images included)
├── models/                # Model architecture and training logic
├── options/               # Argument parsing and configurations
├── util/                  # Utility functions (logging, visualization)
├── images/                # Sample outputs
├── checkpoints/           # Saved models (optional / minimal)
├── docs/                  # Project documentation (PPT, etc.)
│
├── train.py               # Training entry point
├── test.py                # Inference / testing script
├── requirements.txt       # Dependencies
├── README.md              # Documentation
├── .gitignore             # Ignore unnecessary files

---

## 🔁 Project Workflow (File Flow)

train.py  
   ↓  
options/train_options.py  
   ↓  
data/__init__.py → Dataset loader  
   ↓  
models/__init__.py → create_model()  
   ↓  
models/cycle_gan_model.py  
   ↓  
models/networks.py (Generator + Discriminator)  
   ↓  
util/ (logging, visualization, image pool)

---

## 📌 File-Wise Explanation

### 1. train.py
- Entry point for training
- Controls full pipeline
- Calls:
  - TrainOptions → parse arguments
  - create_dataset() → load dataset
  - create_model() → build CycleGAN
  - model.optimize_parameters() → training step

---

### 2. options/
Handles command-line arguments

- train_options.py → training configs  
- test_options.py → testing configs  
- base_options.py → shared configs  

---

### 3. data/
Loads dataset

- unaligned_dataset.py → loads domain A & B images  
- Applies preprocessing and transformations  

---

### 4. models/cycle_gan_model.py (Core Logic)

Implements CycleGAN training:

- Forward pass  
- Loss computation:  
  - GAN Loss  
  - Cycle Consistency Loss  
  - Identity Loss  
- Backpropagation  
- Optimizer updates  

---

### 5. models/networks.py

Defines architectures:

- Generator (ResNet-based)  
- Discriminator (PatchGAN)  

---

### 6. util/

Utility modules:

- image_pool.py → stabilizes GAN training  
- visualizer.py → logs and saves results  
- html.py → generates result webpage  
- util.py → helper functions  

---

### 7. test.py

Runs inference:

- Loads trained model  
- Generates translated images  
- Saves outputs  

---

## 🔁 Training Flow (Conceptual)

Image A → Generator G → Fake B  
Fake B → Generator F → Reconstructed A  

Image B → Generator F → Fake A  
Fake A → Generator G → Reconstructed B  

Loss Functions:
- GAN Loss → Real vs Fake  
- Cycle Loss → A → B → A consistency  
- Identity Loss → preserves color/content  

---

## ⚙️ Installation

pip install -r requirements.txt

---

## 📥 Dataset Setup

Download dataset:

bash ./datasets/download_dataset.sh

Expected structure:

datasets/  
 └── horse2zebra/  
     ├── trainA/  
     ├── trainB/  
     ├── testA/  
     ├── testB/  

---

## 🏋️ Training

python train.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_experiment \
--model cycle_gan

---

## 🧪 Testing

python test.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_experiment \
--model cycle_gan \
--epoch latest

---

## 📊 Results

Generated images are saved in:

results/

---

## 🧠 Key Insights

- CycleGAN does not require paired datasets  
- Uses cycle consistency to preserve structure  
- PatchGAN improves texture realism  
- Image buffer stabilizes training  

---

## 📁 Notes

- Dataset is not included due to size  
- Checkpoints may be excluded or minimal  
- All components are modular and extendable  

---

## 📌 Applications

- Style transfer  
- Domain adaptation  
- Medical imaging  
- Artistic transformations  

---

## 📚 References

Zhu et al., "Unpaired Image-to-Image Translation using CycleGAN", 2017
