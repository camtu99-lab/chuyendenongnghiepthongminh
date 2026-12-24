import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from models import build_model

SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"DeepLabv3+": "deeplabv3plus", "Attention U-Net": "attention_unet", "U-Net": "unet"}
WEIGHTS = Path(__file__).parent / "weights"
# Số liệu tập test (2.295 ảnh) lấy từ output của notebook
RESULTS = pd.DataFrame(
    [["DeepLabv3+", 0.8014, 0.6686, 0.7830, 0.7884, 0.8148, 0.3027],
     ["Attention U-Net", 0.7338, 0.5795, 0.7229, 0.7284, 0.7393, 0.2426],
     ["U-Net", 0.7290, 0.5735, 0.7195, 0.7298, 0.7282, 0.2348]],
    columns=["Mô hình", "Dice", "IoU", "mIoU", "Precision", "Recall", "Boundary F1"])


@st.cache_resource(max_entries=3)
def load_model(key, data):
    """data: nội dung file .pth tải lên, hoặc đường dẫn file trong weights/."""
    source = io.BytesIO(data) if isinstance(data, bytes) else data
    state = torch.load(source, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)  # nhận cả *_last.pth
    model = build_model(key)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model, image):
    x = np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))[None].to(DEVICE)
    return torch.sigmoid(model(x))[0, 0].cpu().numpy()


st.set_page_config(page_title="Phân đoạn vùng bệnh trên lá", page_icon="🌿", layout="wide")
st.title("Phân đoạn vùng bệnh trên cây trồng")

with st.sidebar:
    name = st.selectbox("Mô hình", list(MODELS))
    key = MODELS[name]
    path = WEIGHTS / f"{key}_best.pth"
    upload = st.file_uploader(f"File trọng số {key}_best.pth", type=["pth"], key=key)
    threshold = st.slider("Ngưỡng", 0.05, 0.95, 0.50, 0.05)
    alpha = st.slider("Độ đậm lớp phủ", 0.1, 0.9, 0.45, 0.05)
    st.caption(f"Thiết bị: {DEVICE.upper()}")

tab_predict, tab_results = st.tabs(["Phân đoạn ảnh", "Kết quả tập test"])

with tab_results:
    st.dataframe(RESULTS, hide_index=True)
    st.bar_chart(RESULTS.set_index("Mô hình")[["Dice", "IoU", "mIoU"]], stack=False)
    st.caption("Đo ở ngưỡng 0,5, tính gộp trên toàn bộ pixel. Bài toán nhị phân: bệnh và nền, không phân loại tên bệnh.")

with tab_predict:
    files = st.file_uploader("Ảnh lá cây", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True)
    source = upload.getvalue() if upload else (str(path) if path.exists() else None)
    if source is None:
        st.info(f"Chưa có trọng số. Tải {key}_best.pth ở thanh bên hoặc đặt vào thư mục weights/.")
    elif not files:
        st.info("Chọn một hoặc nhiều ảnh để phân đoạn.")
    else:
        try:
            model = load_model(key, source)
        except Exception as e:
            st.error(f"Không nạp được trọng số. Kiểm tra file có đúng mô hình {name} không.\n\n{e}")
            st.stop()
        for i, f in enumerate(files):
            image = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            prob = predict(model, image)
            mask = Image.fromarray((prob >= threshold).astype(np.uint8) * 255)
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
            m = np.array(mask) > 0
            over = np.array(image)
            over[m] = ((1 - alpha) * over[m] + alpha * np.array([255, 0, 0])).astype(np.uint8)

            st.subheader(f.name)
            a, b, c = st.columns(3)
            a.image(image, caption="Ảnh gốc")
            b.image(mask, caption="Mask dự đoán")
            c.image(over, caption="Vùng bệnh chồng lên ảnh")
            st.metric("Tỷ lệ diện tích ảnh bị dự đoán là bệnh", f"{m.mean():.1%}")
            buf = io.BytesIO()
            mask.save(buf, "PNG")
            st.download_button("Tải mask PNG", buf.getvalue(), f"{Path(f.name).stem}_mask.png",
                               "image/png", key=f"dl{i}")
