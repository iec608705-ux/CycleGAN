import os
import time
import torch
import streamlit as st
from torchvision import transforms
from PIL import Image
from models.networks import define_G
import base64

def get_logo_b64():
    with open("emsys_logo.png", "rb") as f:
        return base64.b64encode(f.read()).decode()

def get_openday_logo_b64():
    with open("openday_logo.png", "rb") as f:
        return base64.b64encode(f.read()).decode()

st.set_page_config(page_title="CycleGAN", page_icon="🤖", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@600;700;800&family=Inter:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d1b3e 0%, #1a3060 50%, #0a1f40 100%);
}
[data-testid="stHeader"] { display: none; }
[data-testid="stSidebar"] { display: none; }
.block-container { padding: 10px 20px 5px 20px !important; max-width: 100% !important; }

div[data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
}

.pipeline-bg {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px; padding: 10px 14px 8px 14px; margin-bottom: 8px;
}
.domain-label {
    font-family: 'Exo 2', sans-serif; font-size: 0.7rem; font-weight: 700;
    color: #b0d4f0; text-align: center; letter-spacing: 1px;
    margin-top: 4px; text-transform: uppercase;
}
.gen-wrapper {
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 6px;
    height: 100%;
    min-height: 260px;
    padding: 10px 0;
    position: relative;
    top: 50%;
    transform: translateY(-50%);
}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div {
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
}
.gen-title {
    font-family: 'Exo 2', sans-serif; font-size: 0.72rem;
    font-weight: 800; color: #ffe082; letter-spacing: 1px; text-transform: uppercase;
}
.gen-row { display: flex; gap: 3px; align-items: center; }
.gen-block { width: 15px; height: 80px; border-radius: 4px; }
.gen-block.enc { background: #81c784; }
.gen-block.res { background: #ef9a9a; }
.gen-block.dec { background: #81c784; }
.gen-sub {
    font-family: 'Exo 2', sans-serif; font-size: 0.58rem;
    color: #ffe082; margin-top: 4px; text-align: center;
}

.footer-bar {
    background: linear-gradient(90deg, #1a3a6e, #0d2050, #1a3a6e);
    border-radius: 6px; padding: 10px 20px;
    text-align: center; margin-top: 6px;
}
.footer-bar span {
    font-family: 'Exo 2', sans-serif; font-size: 0.9rem;
    font-weight: 700; color: #7eb8f7; letter-spacing: 1.5px;
}

div[data-testid="stButton"] > button {
    font-family: 'Exo 2', sans-serif !important;
    font-weight: 800 !important; font-size: 0.78rem !important;
    letter-spacing: 2px !important; text-transform: uppercase !important;
    border-radius: 6px !important; padding: 6px 28px !important;
    border: 2px solid #f48fb1 !important;
    background: linear-gradient(135deg, #8b0000, #e53935) !important;
    color: white !important; width: 100% !important;
    transition: all 0.25s ease !important;
}
div[data-testid="stButton"] > button:hover {
    transform: scale(1.05) !important;
    box-shadow: 0 4px 18px rgba(126,184,247,0.4) !important;
}

div[data-testid="stImage"] img {
    border-radius: 6px; border: 1.5px solid rgba(126,184,247,0.3);
    width: 100%; object-fit: cover;
}
[data-testid="caption"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

INPUT_FOLDER = "inference_input"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_models():
    netG_A = define_G(3,3,64,'resnet_9blocks','instance',False,'normal',0.02)
    netG_B = define_G(3,3,64,'resnet_9blocks','instance',False,'normal',0.02)
    netG_A.load_state_dict(torch.load("checkpoints/cyclegan_paper/latest_net_G_A.pth", map_location=device), strict=False)
    netG_B.load_state_dict(torch.load("checkpoints/cyclegan_paper/latest_net_G_B.pth", map_location=device), strict=False)
    netG_A.to(device).eval()
    netG_B.to(device).eval()
    return netG_A, netG_B

netG_A, netG_B = load_models()

transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

def tensor_to_pil(tensor):
    tensor = tensor.squeeze(0).cpu()
    tensor = (tensor * 0.5 + 0.5).clamp(0,1)
    return transforms.ToPILImage()(tensor)

def render_pipeline(image, fake_img, rec_img):
    st.markdown('<div class="pipeline-bg">', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns([2.0, 0.85, 2.0, 0.85, 2.0])
    with c1:
        st.image(image, use_container_width=True)
        st.markdown('<div class="domain-label">Real Domain A</div>', unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="gen-wrapper">
          <div class="gen-title">Generator 1</div>
          <div class="gen-row">
            <div class="gen-block enc"></div><div class="gen-block enc"></div><div class="gen-block enc"></div>
            <div class="gen-block res"></div><div class="gen-block res"></div><div class="gen-block res"></div>
            <div class="gen-block res"></div><div class="gen-block res"></div><div class="gen-block res"></div>
            <div class="gen-block dec"></div><div class="gen-block dec"></div><div class="gen-block dec"></div>
          </div>
          <div class="gen-sub">Fake Image Generated</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.image(fake_img, use_container_width=True)
        st.markdown('<div class="domain-label">Fake Domain B</div>', unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="gen-wrapper">
          <div class="gen-title">Generator 2</div>
          <div class="gen-row">
            <div class="gen-block enc"></div><div class="gen-block enc"></div><div class="gen-block enc"></div>
            <div class="gen-block res"></div><div class="gen-block res"></div><div class="gen-block res"></div>
            <div class="gen-block res"></div><div class="gen-block res"></div><div class="gen-block res"></div>
            <div class="gen-block dec"></div><div class="gen-block dec"></div><div class="gen-block dec"></div>
          </div>
          <div class="gen-sub">Reconstructed Real Image</div>
        </div>""", unsafe_allow_html=True)
    with c5:
        st.image(rec_img, use_container_width=True)
        st.markdown('<div class="domain-label">Reconstructed Domain A</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Session state ──
if "running" not in st.session_state:
    st.session_state.running = True
if "current_img_idx" not in st.session_state:
    st.session_state.current_img_idx = 0

logo_b64 = get_logo_b64()
od_b64   = get_openday_logo_b64()

# ── Header ──
hcol1, hcol2, hcol3 = st.columns([1.2, 4.5, 1.2])
with hcol1:
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:flex-start;height:80px;padding-left:4px;">
      <img src="data:image/png;base64,{logo_b64}"
           style="height:72px;width:auto;object-fit:contain;">
    </div>""", unsafe_allow_html=True)

with hcol2:
    st.markdown("""
    <div style="text-align:center;padding:18px 0 4px 0;">
      <span style="font-family:'Exo 2',sans-serif;font-size:1.35rem;font-weight:800;
                   color:#e8f4ff;letter-spacing:0.5px;">
        CycleGAN &nbsp;:&nbsp; Unpaired Image-to-Image Translation
      </span>
    </div>""", unsafe_allow_html=True)

with hcol3:
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:flex-end;height:80px;padding-right:4px;">
      <img src="data:image/png;base64,{od_b64}"
           style="height:190px;width:auto;object-fit:contain;mix-blend-mode:screen;">
    </div>""", unsafe_allow_html=True)

# ── Main pipeline ──
image_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith((".jpg",".png",".jpeg"))])

if not image_files:
    st.warning("No images found in `inference_input/` folder.")
else:
    placeholder     = st.empty()
    footer_placeholder = st.empty()

    if st.session_state.running:
        idx = st.session_state.current_img_idx % len(image_files)
        image = Image.open(os.path.join(INPUT_FOLDER, image_files[idx])).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            fake = netG_A(input_tensor)
            rec  = netG_B(fake)

        fake_img = tensor_to_pil(fake)
        rec_img  = tensor_to_pil(rec)

        with placeholder.container():
            render_pipeline(image, fake_img, rec_img)

        with footer_placeholder.container():
            st.markdown("""
            <div class="footer-bar">
              <span>Guntur Yaswanth &nbsp;&nbsp;&nbsp;&nbsp; Gautam &nbsp;&nbsp;&nbsp;&nbsp; Kishan Baranwal &nbsp;&nbsp;&nbsp;&nbsp; Deepak Kush Sharma</span>
            </div>""", unsafe_allow_html=True)
            fcol1, fcol2 = st.columns([8, 1])
            with fcol2:
                if st.button("⏹  STOP", key="toggle_btn"):
                    st.session_state.running = False
                    st.rerun()

        st.session_state.current_img_idx += 1
        time.sleep(2)
        st.rerun()

    else:
        idx = max((st.session_state.current_img_idx - 1), 0) % len(image_files)
        image = Image.open(os.path.join(INPUT_FOLDER, image_files[idx])).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            fake = netG_A(input_tensor)
            rec  = netG_B(fake)

        fake_img = tensor_to_pil(fake)
        rec_img  = tensor_to_pil(rec)

        with placeholder.container():
            render_pipeline(image, fake_img, rec_img)

        with footer_placeholder.container():
            st.markdown("""
            <div class="footer-bar">
              <span>Guntur Yaswanth &nbsp;&nbsp;&nbsp;&nbsp; Gautam &nbsp;&nbsp;&nbsp;&nbsp; Kishan Baranwal &nbsp;&nbsp;&nbsp;&nbsp; Deepak Kus Sharma</span>
            </div>""", unsafe_allow_html=True)
            fcol1, fcol2 = st.columns([8, 1])
            with fcol2:
                if st.button("▶  START", key="toggle_btn"):
                    st.session_state.running = True
                    st.rerun()