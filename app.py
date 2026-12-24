import io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from models import build_model

ROOT = Path(__file__).parent
DATA = ROOT / "data"
NAMES = {"deeplabv3plus": "DeepLabv3+ (ResNet50)", "attention_unet": "Attention U-Net", "unet": "U-Net"}

st.set_page_config(page_title="Phân đoạn vùng bệnh trên lá", page_icon="🍃", layout="wide")

def extract(z):
    """Lấy file từ result.zip hoặc các zip 1_, 2_, 4_ (kể cả zip lồng trong zip)."""
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            base = Path(m).name
            if "__MACOSX" in m or not base or base.startswith("."):
                continue
            inner = base.endswith(".zip") and base.startswith(("1_", "2_", "4_"))
            if inner or base.endswith((".pth", ".csv", ".png")):
                out = DATA / base
                if not out.exists():
                    tmp = DATA / (base + ".tmp")
                    tmp.write_bytes(f.read(m))
                    tmp.replace(out)
                if inner:
                    extract(out)

def unpack():
    DATA.mkdir(exist_ok=True)
    # tìm trong thư mục app và thư mục chứa nó (nơi thường giải nén result.zip)
    for folder in (ROOT, ROOT.parent):
        for pat in ("result*.zip", "[124]_*.zip", "result/[124]_*.zip", "result*/result/[124]_*.zip"):
            for z in folder.glob(pat):
                extract(z)

def find(name):
    for folder in (DATA, ROOT, ROOT.parent / "result"):
        hit = next(folder.rglob(name), None)
        if hit:
            return hit

@st.cache_resource
def load(name):
    model = build_model(name)
    ck = torch.load(find(f"{name}_best.pth"), map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(ck, dict) and key in ck:
            ck = ck[key]
            break
    model.load_state_dict(ck)
    return model.eval()

@torch.inference_mode()
def predict(name, img):
    x = np.asarray(img.resize((256, 256), Image.Resampling.BILINEAR), np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None]
    p = torch.sigmoid(load(name)(x))[0, 0].numpy()
    return np.asarray(Image.fromarray(p).resize(img.size, Image.Resampling.BILINEAR))

def overlay(img, mask, alpha):
    a = np.asarray(img).astype(np.float32).copy()
    a[mask] = (1 - alpha) * a[mask] + alpha * np.array([255, 0, 0])
    return a.astype(np.uint8)

unpack()
models = [m for m in NAMES if find(f"{m}_best.pth")]
st.title("Phân đoạn vùng bệnh trên lá cây")
if not models:
    st.error("Chưa thấy trọng số. Chép file result.zip (không cần giải nén) vào thư mục dưới đây, rồi tải lại trang.")
    st.code(str(ROOT), language=None)
    st.stop()

with st.sidebar:
    name = st.selectbox("Mô hình", models, format_func=NAMES.get)
    thr = st.slider("Ngưỡng phân đoạn", 0.05, 0.95, 0.50, 0.05)
    alpha = st.slider("Độ đậm lớp phủ", 0.1, 0.9, 0.45, 0.05)
    compare = st.checkbox("So sánh các mô hình")

tab1, tab2 = st.tabs(["Phân đoạn ảnh", "Kết quả trên tập test"])
with tab1:
    up = st.file_uploader("Tải ảnh lá cây (JPG, PNG)", type=["jpg", "jpeg", "png", "bmp"])
    if up is None:
        st.info("Tải lên một ảnh lá để xem vùng bệnh được tô đỏ.")
    else:
        img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
        chosen = models if compare else [name]
        cols = st.columns(len(chosen) + 1)
        cols[0].image(img, caption="Ảnh gốc", width="stretch")
        for col, m in zip(cols[1:], chosen):
            with st.spinner(f"Đang chạy {NAMES[m]}"):
                mask = predict(m, img) >= thr
            col.image(overlay(img, mask, alpha), caption=NAMES[m], width="stretch")
            col.metric("Diện tích vùng bệnh / toàn ảnh", f"{mask.mean():.2%}")
            buf = io.BytesIO()
            Image.fromarray(mask.astype(np.uint8) * 255).save(buf, "PNG")
            col.download_button("Tải mask PNG", buf.getvalue(), f"mask_{m}.png", "image/png", key=m)
        st.caption("Tỷ lệ tính trên cả khung ảnh (gồm nền), không phải trên diện tích lá.")

with tab2:
    if find("test_results.csv"):
        df = pd.read_csv(find("test_results.csv"))
        df["model"] = df["model"].map(NAMES)
        st.dataframe(df.round(4), hide_index=True)
    for f, cap in [("fig_metrics_comparison.png", "So sánh chỉ số"), ("fig_learning_curves.png", "Đường cong huấn luyện"),
                   ("fig_qualitative_comparison.png", "So sánh trực quan"), ("fig_iou_by_lesion_size.png", "IoU theo kích thước vùng bệnh"),
                   ("fig_attention_gate_maps.png", "Bản đồ attention")]:
        if find(f):
            st.subheader(cap)
            st.image(str(find(f)))
