
# CycleGAN Image-to-Image Translation

This project implements an unpaired image-to-image translation model using **CycleGAN**.
It learns mappings between two visual domains without requiring paired supervision.

---

## 🚀 Features

* Unpaired image translation (Horse ↔ Zebra)
* Cycle consistency learning
* Identity preservation
* Adversarial training (GAN)
* Modular training and inference pipeline
* Experiment-driven tuning and analysis

---

## 📂 Project Structure

```
CycleGAN/
│
├── datasets/              
├── models/                
├── options/               
├── util/                  
├── images/                
├── checkpoints/           
├── docs/                  
│
├── train.py               
├── test.py                
├── requirements.txt       
├── README.md              
├── .gitignore             
```

---

## 🔁 Project Workflow (File Flow)

```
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
models/networks.py  
   ↓  
util/ (logging, visualization, image pool)
```

---

## 📌 Core Components

### 1. train.py

Controls the full pipeline:

* Argument parsing
* Dataset creation
* Model initialization
* Training loop execution

---

### 2. options/

Handles configuration:

* `base_options.py` → shared configs + device setup
* `train_options.py` → training-specific parameters
* `test_options.py` → inference parameters

---

### 3. data/

* `unaligned_dataset.py` → loads domain A & B independently
* Applies preprocessing and transformations

---

### 4. models/cycle_gan_model.py

Implements the core CycleGAN logic:

* Forward pass
* GAN loss
* Cycle consistency loss
* Identity loss
* Backpropagation
* Optimizer updates

---

### 5. models/networks.py

Defines:

* Generator (ResNet-based)
* Discriminator (PatchGAN)

---

### 6. util/

* `image_pool.py` → stabilizes GAN training
* `visualizer.py` → logging & visualization
* `html.py` → result webpage generation

---

### 7. test.py

* Loads trained model
* Performs inference
* Saves generated images

---

## 🔁 Training Flow (Conceptual)

```
A → G → Fake B → F → Reconstructed A  
B → F → Fake A → G → Reconstructed B
```

Losses:

* GAN Loss
* Cycle Consistency Loss
* Identity Loss

---

# 🔬 Research-Level Training Insights & Observations

## ⚙️ 1. Batch Size Sensitivity

* **Finding:** Batch size > 1 degrades output quality significantly
* **Effect:**

  * Texture smoothing (loss of high-frequency details)
  * Mode averaging behavior
* **Reason:**

  * Instance Normalization removes batch statistics dependency
  * Larger batch disrupts style consistency

✅ Optimal:

```
batch_size = 1
```

---

## ⚙️ 2. Cycle Consistency vs Identity Trade-off

* Increasing **cycle loss weight**:

  * Improves structure preservation
  * But reduces stylistic transformation strength

* Increasing **identity loss weight**:

  * Preserves color distribution
  * Prevents unnecessary mapping distortion

⚠️ Observation:

* Overweight identity loss → model learns near identity mapping
* Underweight identity loss → severe color shifts

---

## ⚙️ 3. Adversarial Instability

### Observed behavior:

* Oscillating generator outputs
* Discriminator overpowering generator

### Root cause:

* Imbalance in generator vs discriminator learning dynamics

### Stabilization strategies:

* Learning rate: `0.0002`
* Use of **image buffer (ImagePool)**
* Equal update scheduling

---

## ⚙️ 4. Role of Image Pool (Critical)

Without buffer:

* Discriminator overfits to recent fake samples
* Training becomes unstable

With buffer:

* Historical fake samples introduce diversity
* Improves convergence stability

---

## ⚙️ 5. Mode Collapse Behavior

### Symptoms:

* Repetitive outputs across inputs

### Cause:

* Generator converges to limited modes
* Weak adversarial pressure

### Mitigation:

* Cycle consistency constraint
* Identity loss
* PatchGAN discriminator

---

## ⚙️ 6. PatchGAN Impact

* Operates on **local patches instead of full image**
* Encourages:

  * Texture realism
  * High-frequency detail preservation

Observation:

* Without PatchGAN → outputs appear globally correct but locally blurry

---

## ⚙️ 7. Learning Rate Decay Importance

Training phases:

| Phase          | Behavior       |
| -------------- | -------------- |
| Initial epochs | Rapid learning |
| Later epochs   | Fine-tuning    |

Without decay:

* Model oscillates around suboptimal minima

With decay:

* Converges smoothly

---

## ⚙️ 8. Data Distribution Mismatch

* If domains are highly dissimilar:

  * Training becomes unstable
  * Cycle loss dominates

Example:

* Horse ↔ Zebra → manageable
* Human ↔ Landscape → difficult

---

## ⚙️ 9. Generator Capacity vs Overfitting

* Small generator:

  * Underfitting
* Large generator:

  * Memorization risk

Balanced architecture (ResNet-9 blocks) worked best.

---

## ⚙️ 10. Training Duration Reality

* < 50 epochs → incomplete mapping
* 100–200 epochs → meaningful results
* > 200 epochs → diminishing returns

---

## ⚙️ 11. Identity Loss Effect on Color Mapping

Without identity loss:

* Zebra stripes appear unnatural
* Color bleeding occurs

With identity loss:

* Natural texture-color alignment

---

## ⚙️ 12. Domain Mapping Directionality

* A → B and B → A are **not symmetric tasks**
* One direction often learns faster

---

## ⚙️ 13. Failure Cases Observed

* Background distortion
* Partial object transformation
* Texture leakage

These indicate:

* Weak cycle constraint
* Insufficient training

---

# ⚠️ Hardware Limitations (Jetson Nano Deployment Experience)

## 🧠 Observed Environment Constraints

Training was attempted on a **low-resource embedded system (Jetson platform)** with:

* Limited RAM
* Limited VRAM
* Lower compute throughput compared to standard GPUs

---

## 🚨 Issues Encountered

### 1. Extremely Slow Training

* Each epoch took significantly longer than expected
* Batch processing was bottlenecked by memory bandwidth

**Impact:**

* Training became impractical for full convergence
* Iteration cycles (experiment → result → tuning) slowed down drastically

---

### 2. System Freezing / No Response

* During training:

  * System became unresponsive
  * Occasional hangs when loading batches or computing gradients

**Root Cause:**

* RAM exhaustion
* GPU memory overflow
* Swap memory pressure

---

### 3. Data Loading Bottleneck

* Disk I/O + preprocessing slowed pipeline
* Transformation operations added overhead

---

## ⚙️ Workarounds Applied

### ✅ Reduced Batch Size

```id="z9m0s2"
batch_size = 1
```

* Essential to prevent memory crashes
* Also aligned with CycleGAN best practice

---

### ✅ Reduced Image Size

```id="4p2zj7"
load_size = 256  
crop_size = 256
```

* Lower resolution reduced memory footprint
* Trade-off: slight loss in fine details

---

### ✅ Disabled Heavy Logging / Visualization

* Reduced runtime overhead
* Prevented additional memory usage

---

### ✅ Limited Dataset Size (for testing)

* Used subset for faster iteration
* Full dataset used only when stable

---

## ❌ What Did NOT Work Well

* Increasing batch size → immediate instability
* High-resolution images → memory crash
* Running multiple processes → system freeze

---

## 📉 Practical Limitation

Even after optimizations:

* Training remained **slow and inefficient**
* Not suitable for full-scale CycleGAN training

---

## 🧠 Key Insight

CycleGAN is:

* **Compute-intensive**
* **Memory-sensitive**
* **Not ideal for edge devices during training**

👉 Jetson is suitable for:

* Inference
* Lightweight models

👉 Not suitable for:

* Full GAN training (especially CycleGAN)

---

## 🎯 Recommendation

For effective training:

* Use:

  * Dedicated GPU (≥ 8GB VRAM)
* Use Jetson only for:

  * Model deployment
  * Real-time inference

---


# ⚙️ Installation

```
pip install -r requirements.txt
```

---

## 📥 Dataset Setup

```
datasets/
 └── horse2zebra/
     ├── trainA/
     ├── trainB/
     ├── testA/
     ├── testB/
```

---

## 🏋️ Training

```
python train.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_experiment \
--model cycle_gan \
--batch_size 1
```

---

## 🧪 Testing

```
python test.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_experiment \
--model cycle_gan \
--epoch latest
```

---

## 📊 Results

```
results/
```

---

# 🧠 Key Takeaways

* CycleGAN works without paired data but requires strong constraints
* Stability depends on multiple interacting components
* Proper loss balancing is critical
* Training is sensitive to hyperparameters
* Image buffer is essential for stable GAN training

---

# 📌 Applications

* Style transfer
* Domain adaptation
* Medical imaging
* Artistic transformation

---

# 📚 Reference

Zhu et al., 2017
"Unpaired Image-to-Image Translation using CycleGAN"

---


