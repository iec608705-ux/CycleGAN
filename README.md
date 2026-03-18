# 🚀 CycleGAN Image-to-Image Translation Project (with Streamlit UI)

## 📌 Overview

This project implements the original **CycleGAN (2017)** model for **unpaired image-to-image translation**, specifically trained on the *horse ↔ zebra* dataset.

It includes:

* ✅ Full CycleGAN training pipeline (PyTorch)
* ✅ Testing & inference
* ✅ Streamlit web app for interactive image translation
* ✅ Reproducible setup with original paper configuration

---

## 🧠 Model Background

CycleGAN was proposed in
**“Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks” (ICCV 2017)**.

Key idea:

* Learn mappings:

  * G: Horse → Zebra
  * F: Zebra → Horse
* Without paired data
* Using:

  * Adversarial Loss (LSGAN)
  * Cycle Consistency Loss (L1)
  * Identity Loss

---

## 📂 Project Structure

```
pytorch-CycleGAN-and-pix2pix/
│
├── datasets/
│   └── horse2zebra/
│
├── checkpoints/
│   └── cyclegan_paper/
│
├── results/
│   └── cyclegan_paper/
│
├── streamlit_app/
│   └── app.py
│
├── train.py
├── test.py
├── models/
├── util/
└── README.md
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git
cd pytorch-CycleGAN-and-pix2pix
```

---

### 2️⃣ Create Environment

```bash
conda create -n cyclegan python=3.8
conda activate cyclegan
```

---

### 3️⃣ Install Dependencies

```bash
pip install torch torchvision
pip install -r requirements.txt
pip install dominate wandb streamlit pillow
```

---

## 📦 Dataset Setup

Download official dataset:

```bash
bash ./datasets/download_cyclegan_dataset.sh horse2zebra
```

Expected structure:

```
trainA (horses)
trainB (zebras)
testA
testB
```

---

## 🏋️ Training 

```bash
export CUDA_VISIBLE_DEVICES=3

python train.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_paper \
--model cycle_gan \
--dataset_mode unaligned \
--batch_size 1 \
--load_size 286 \
--crop_size 256 \
--preprocess resize_and_crop \
--netG resnet_9blocks \
--netD basic \
--n_epochs 100 \
--n_epochs_decay 100 \
--lr 0.0002 \
--beta1 0.5 \
--lambda_A 10 \
--lambda_B 10 \
--lambda_identity 0.5
```

---

## 🧪 Testing / Inference

```bash
python test.py \
--dataroot ./datasets/horse2zebra \
--name cyclegan_paper \
--model cycle_gan \
--epoch latest
```

Results saved in:

```
results/cyclegan_paper/test_latest/images
```

---

## 🌐 Streamlit Web App

### 📌 Features

* Upload an image
* Convert Horse → Zebra or Zebra → Horse
* Real-time inference

---

### ▶️ Run Streamlit App

```bash
cd streamlit_app
streamlit run app.py
```

---

### 🧾 Sample `app.py`

```python
import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
from models import create_model
from options.test_options import TestOptions

st.title("CycleGAN Image Translator")

option = st.selectbox("Select Translation", ["Horse → Zebra", "Zebra → Horse"])

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Input Image", use_column_width=True)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img_tensor = transform(image).unsqueeze(0)

    opt = TestOptions().parse()
    opt.name = "cyclegan_paper"
    opt.model = "cycle_gan"

    model = create_model(opt)
    model.setup(opt)

    if option == "Horse → Zebra":
        model.netG_A.eval()
        output = model.netG_A(img_tensor)
    else:
        model.netG_B.eval()
        output = model.netG_B(img_tensor)

    output = (output.squeeze().permute(1,2,0).detach().numpy() + 1) / 2

    st.image(output, caption="Generated Image", use_column_width=True)
```

---

## 📊 Results

* Sharp zebra stripe generation after ~100 epochs
* Stable convergence at ~200 epochs
* Minor oscillations during training (normal GAN behavior)

---

## ⚠️ Key Observations

* Batch size **must be 1** (critical)
* GAN training is **non-monotonic**
* More epochs ≠ better results
* Cycle loss ensures structure preservation
* Identity loss affects sharpness

---

## 🚀 Future Improvements

* Add FID evaluation
* Deploy on HuggingFace / Streamlit Cloud
* Extend to custom datasets
* Add real-time webcam translation

---

## 👨‍💻 Author

**Yaswanth Guntur**

---

## 📜 License

MIT License

---

## ⭐ Acknowledgements

* Official CycleGAN repository
* PyTorch community
* ICCV 2017 paper authors

---

## 🎯 Conclusion

This project successfully reproduces the original CycleGAN results and extends it with a user-friendly Streamlit interface for real-time image translation.
