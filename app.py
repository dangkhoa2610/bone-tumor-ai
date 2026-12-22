import os
import io
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import plotly.express as px
from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ==========================================
# 1. CẤU HÌNH TRANG & HẰNG SỐ
# ==========================================
st.set_page_config(
    page_title="Hệ thống Chẩn đoán U Xương 2 Giai đoạn",
    page_icon="🦴",
    layout="wide"
)

CLASS_NAMES = ["Normal (Bình thường)", "Benign (U lành tính)", "Malignant (U ác tính)"]
SHORT_NAMES = ["Normal", "Benign", "Malignant"]
WEIGHTS_DIR = "weights"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. TIỀN XỬ LÝ ẢNH STAGE 2 (CLAHE + LETTERBOX)
# ==========================================
class MRIPreprocessor:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def apply_clahe(self, image_rgb):
        h, w = image_rgb.shape[:2]
        if min(h, w) < 64:
            clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(2, 2))
        elif min(h, w) < 150:
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
        else:
            clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)

        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2RGB)

    def letterbox_resize(self, image_rgb, target_size=(224, 224), pad_color=(0, 0, 0)):
        h, w = image_rgb.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_LANCZOS4
        resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

        canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas

    def process_array(self, img_rgb, target_size=(224, 224)):
        if min(img_rgb.shape[:2]) < 40:
            img_rgb = cv2.GaussianBlur(img_rgb, (3, 3), 0)
        img_clahe = self.apply_clahe(img_rgb)
        return self.letterbox_resize(img_clahe, target_size=target_size)

transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# ==========================================
# 3. NẠP MÔ HÌNH STAGE 1 & STAGE 2
# ==========================================
@st.cache_resource
def load_stage1_yolo():
    return YOLO(os.path.join(WEIGHTS_DIR, "best.pt"))

@st.cache_resource
def load_stage2_models():
    models_dict = {}
    
    # 1. DenseNet-121
    ckpt1 = torch.load(os.path.join(WEIGHTS_DIR, "best_densenet121.pth"), map_location=DEVICE)
    state1 = ckpt1['model_state_dict'] if 'model_state_dict' in ckpt1 else ckpt1
    try:
        m_dense = timm.create_model('densenet121', pretrained=False, num_classes=3)
        m_dense.load_state_dict(state1)
    except RuntimeError:
        m_dense = models.densenet121(weights=None)
        m_dense.classifier = nn.Linear(m_dense.classifier.in_features, 3)
        m_dense.load_state_dict(state1)
    models_dict["DenseNet-121"] = m_dense.to(DEVICE).eval()

    # 2. EfficientNetV2-S
    ckpt2 = torch.load(os.path.join(WEIGHTS_DIR, "best_efficientnetv2_s.pth"), map_location=DEVICE)
    state2 = ckpt2['model_state_dict'] if 'model_state_dict' in ckpt2 else ckpt2
    try:
        m_eff = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=3)
        m_eff.load_state_dict(state2)
    except RuntimeError:
        m_eff = timm.create_model('efficientnetv2_s', pretrained=False, num_classes=3)
        m_eff.load_state_dict(state2)
    models_dict["EfficientNetV2-S"] = m_eff.to(DEVICE).eval()

    # 3. Swin-Tiny
    ckpt3 = torch.load(os.path.join(WEIGHTS_DIR, "best_swin_tiny.pth"), map_location=DEVICE)
    state3 = ckpt3['model_state_dict'] if 'model_state_dict' in ckpt3 else ckpt3
    m_swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=3)
    m_swin.load_state_dict(state3)
    models_dict["Swin-Tiny"] = m_swin.to(DEVICE).eval()

    return models_dict

# ==========================================
# 4. CÁC HÀM PHÂN TÍCH CHUYÊN SÂU (TÍNH NĂNG 2 & 3)
# ==========================================
def generate_gradcam(model_name, model, input_tensor, rgb_img_float):
    if model_name == "DenseNet-121":
        target_layers = [model.features[-1]]
    elif model_name == "EfficientNetV2-S":
        target_layers = [model.conv_head] if hasattr(model, 'conv_head') else [model.features[-1]]
    else:
        return None

    cam = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    return show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

def compute_tumor_morphometrics(yolo_result, img_shape):
    """Tính năng 2: Đo lường định lượng hình thái khối u từ Segmentation Mask"""
    h, w = img_shape[:2]
    total_pixels = h * w
    num_det = len(yolo_result.boxes)
    
    if num_det == 0:
        return {
            "detected": False,
            "count": 0,
            "max_conf": 0.0,
            "area_ratio": 0.0,
            "bbox_size": "0 x 0 px",
            "circularity": 0.0,
            "shape_desc": "Không phát hiện vùng tổn thương"
        }
    
    max_conf = float(yolo_result.boxes.conf.max()) * 100
    best_idx = int(torch.argmax(yolo_result.boxes.conf))
    box = yolo_result.boxes.xyxy[best_idx].cpu().numpy()
    bw, bh = int(box[2] - box[0]), int(box[3] - box[1])
    
    # Tính diện tích & độ tròn từ mask nếu có
    if yolo_result.masks is not None:
        mask_data = yolo_result.masks.data[best_idx].cpu().numpy()
        mask_resized = cv2.resize(mask_data, (w, h), interpolation=cv2.INTER_NEAREST)
        binary_mask = (mask_resized > 0.5).astype(np.uint8)
        
        tumor_pixels = int(np.sum(binary_mask))
        area_ratio = (tumor_pixels / total_pixels) * 100
        
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_cnt = max(contours, key=cv2.contourArea)
            area_cnt = cv2.contourArea(largest_cnt)
            perimeter = cv2.arcLength(largest_cnt, True)
            circularity = (4 * np.pi * area_cnt / (perimeter ** 2)) if perimeter > 0 else 0.0
        else:
            circularity = 0.0
    else:
        tumor_pixels = bw * bh
        area_ratio = (tumor_pixels / total_pixels) * 100
        circularity = 0.0

    if circularity >= 0.70:
        shape_desc = "Ranh giới tương đối tròn đều"
    elif circularity >= 0.45:
        shape_desc = "Hình thái bầu dục / hơi bất quy tắc"
    else:
        shape_desc = "Bờ nham nhở / xâm lấn bất quy tắc"

    return {
        "detected": True,
        "count": num_det,
        "max_conf": max_conf,
        "area_ratio": area_ratio,
        "bbox_size": f"{bw} x {bh} px",
        "circularity": circularity,
        "shape_desc": shape_desc
    }

def build_diagnostic_report_image(filename, img_raw, yolo_rgb, clahe_rgb, cam_rgb, morph, pred_label, confidence, final_probs, model_choice):
    """Tính năng 3: Tạo ảnh Phiếu Kết Quả Chẩn Đoán tổng hợp (PNG độ phân giải cao)"""
    W, H = 1280, 760
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    # Header nền xanh y khoa
    draw.rectangle([(0, 0), (W, 85)], fill=(20, 61, 102))
    
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 26)
        font_sub = ImageFont.truetype("arial.ttf", 16)
        font_bold = ImageFont.truetype("arialbd.ttf", 18)
        font_reg = ImageFont.truetype("arial.ttf", 16)
    except IOError:
        font_title = font_sub = font_bold = font_reg = ImageFont.load_default()

    draw.text((30, 18), "PHIEU KET QUA HO TRO CHAN DOAN HINH ANH XUONG (AI-CDSS)", fill=(255, 255, 255), font=font_title)
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    draw.text((30, 54), f"Ma tep anh: {filename[:45]}   |   Thoi gian phan tich: {now_str}", fill=(210, 230, 250), font=font_sub)

    # 4 Khung ảnh trực quan ở hàng trên
    imgs = [
        (img_raw, "1. Anh dau vao goc"),
        (yolo_rgb, "2. Stage 1: YOLOv8-seg"),
        (clahe_rgb, "3. Stage 2: CLAHE"),
        (cam_rgb if cam_rgb is not None else clahe_rgb, "4. Stage 2: Grad-CAM")
    ]
    thumb_size = 275
    start_x = 35
    gap = 35
    for i, (arr, cap) in enumerate(imgs):
        x = start_x + i * (thumb_size + gap)
        y = 110
        pil_thumb = Image.fromarray(arr).resize((thumb_size, thumb_size))
        canvas.paste(pil_thumb, (x, y))
        draw.rectangle([(x-1, y-1), (x+thumb_size, y+thumb_size)], outline=(180, 190, 200), width=2)
        draw.text((x + 10, y + thumb_size + 8), cap, fill=(40, 40, 40), font=font_bold)

    # Đường kẻ phân cách
    draw.line([(35, 435), (W - 35, 435)], fill=(200, 205, 210), width=2)

    # Cột trái: Kết quả Stage 1 (Hình thái học)
    draw.text((35, 455), "I. PHAN TICH DINH LUONG HINH THAI (STAGE 1 - YOLOv8-SEG)", fill=(20, 61, 102), font=font_bold)
    if morph["detected"]:
        s1_lines = [
            f"- So vung nghi ngo ton thuong: {morph['count']} vung (Do tu tin: {morph['max_conf']:.1f}%)",
            f"- Ty le dien tich ton thuong: {morph['area_ratio']:.2f}% dien tich anh",
            f"- Kich thuoc khung bao (Rong x Cao): {morph['bbox_size']}",
            f"- Chi so do tron (Circularity): {morph['circularity']:.3f} ({morph['shape_desc']})"
        ]
    else:
        s1_lines = ["- Khong phat hien vung khoi u ro rang o nguong hien tai."]
    for idx, line in enumerate(s1_lines):
        draw.text((45, 490 + idx * 32), line, fill=(50, 50, 50), font=font_reg)

    # Cột phải: Kết luận Stage 2 (Phân loại)
    draw.text((660, 455), f"II. KET LUAN PHAN LOAI ({model_choice.upper()})", fill=(20, 61, 102), font=font_bold)
    pred_idx = int(np.argmax(final_probs))
    badge_color = (200, 45, 45) if pred_idx == 2 else ((215, 130, 15) if pred_idx == 1 else (35, 150, 75))
    draw.rectangle([(660, 490), (W - 35, 540)], fill=badge_color)
    draw.text((675, 504), f"KET LUAN: {pred_label.upper()}  ({confidence:.2f}%)", fill=(255, 255, 255), font=font_bold)

    for idx, (cname, prob) in enumerate(zip(CLASS_NAMES, final_probs)):
        draw.text((665, 558 + idx * 28), f"- {cname}: {prob*100:.2f}%", fill=(50, 50, 50), font=font_reg)

    # Footer
    draw.text((35, H - 38), "Luu y: Ket qua duoc xuat tu he thong nghien cuu khoa hoc AI-Bone, chi mang tinh chat tham khao ho tro chan doan.", fill=(120, 120, 120), font=font_sub)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()

def run_full_inference(img_raw, yolo_model, models_dict, preprocessor, conf_thresh, model_choice):
    """Hàm chạy trọn gói cả 2 giai đoạn cho 1 ảnh"""
    # Stage 1
    yolo_res = yolo_model.predict(source=img_raw, conf=conf_thresh, verbose=False)[0]
    yolo_rgb = cv2.cvtColor(yolo_res.plot(), cv2.COLOR_BGR2RGB)
    morph = compute_tumor_morphometrics(yolo_res, img_raw.shape)

    # Stage 2
    img_processed = preprocessor.process_array(img_raw, target_size=(224, 224))
    input_tensor = transform(image=img_processed)["image"].unsqueeze(0).to(DEVICE)

    probs_dict = {}
    with torch.no_grad():
        for m_name, m_obj in models_dict.items():
            logits = m_obj(input_tensor)
            probs_dict[m_name] = F.softmax(logits, dim=1).cpu().numpy()[0]

    if model_choice == "Ensemble (Kết hợp cả 3 mô hình)":
        final_probs = np.mean(list(probs_dict.values()), axis=0)
        cam_target = "DenseNet-121"
    else:
        final_probs = probs_dict[model_choice]
        cam_target = "EfficientNetV2-S" if model_choice == "EfficientNetV2-S" else "DenseNet-121"

    rgb_float = img_processed.astype(np.float32) / 255.0
    cam_image = generate_gradcam(cam_target, models_dict[cam_target], input_tensor, rgb_float)

    return yolo_rgb, morph, img_processed, cam_image, cam_target, final_probs, probs_dict

# ==========================================
# 5. GIAO DIỆN NGƯỜI DÙNG (2 TABS CHỨC NĂNG)
# ==========================================
st.title("🦴 Hệ thống Hỗ trợ Chẩn đoán U Xương 2 Giai đoạn")
st.markdown(
    "**Kiến trúc Pipeline:** `Stage 1: YOLOv8-seg` (Định vị, phân vùng & đo hình thái) "
    "$\\rightarrow$ `Stage 2: Ensemble Deep Learning` (Phân loại & giải thích Grad-CAM)."
)

with st.sidebar:
    st.header("⚙️ Cấu hình Giai đoạn 1 (YOLO)")
    conf_thresh = st.slider("Ngưỡng tự tin phát hiện vùng u (Conf):", 0.10, 0.90, 0.25, 0.05)
    
    st.divider()
    st.header("🧠 Cấu hình Giai đoạn 2 (Phân loại)")
    model_choice = st.selectbox(
        "Chọn mô hình phân loại:",
        ["Ensemble (Kết hợp cả 3 mô hình)", "DenseNet-121", "EfficientNetV2-S", "Swin-Tiny"]
    )
    st.info(
        "**Tính năng nâng cao:**\n"
        "- Đo tỷ lệ diện tích & độ tròn khối u từ Mask.\n"
        "- Xuất Phiếu kết quả PNG độ phân giải cao.\n"
        "- Đánh giá hàng loạt nhiều ảnh xuất file CSV."
    )
    st.warning("⚠️ **Lưu ý:** Kết quả phục vụ mục đích nghiên cứu khoa học, không thay thế chẩn đoán lâm sàng.")

# Nạp sẵn mô hình & preprocessor
yolo_model = load_stage1_yolo()
models_dict = load_stage2_models()
preprocessor = MRIPreprocessor()

tab1, tab2 = st.tabs(["🔍 Chẩn đoán Đơn lẻ & Xuất Phiếu", "📊 Đánh giá Hàng loạt (Batch Inference)"])

# ------------------------------------------
# TAB 1: CHẨN ĐOÁN ĐƠN LẺ + ĐO HÌNH THÁI + TẢI PHIẾU
# ------------------------------------------
with tab1:
    uploaded_file = st.file_uploader("Tải lên 1 ảnh chụp X-quang / MRI xương (JPG, PNG)...", type=["jpg", "jpeg", "png"], key="single_up")

    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert("RGB")
        img_raw = np.array(image_pil)

        yolo_rgb, morph, img_processed, cam_image, cam_target, final_probs, probs_dict = run_full_inference(
            img_raw, yolo_model, models_dict, preprocessor, conf_thresh, model_choice
        )

        pred_idx = int(np.argmax(final_probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = final_probs[pred_idx] * 100

        # Hàng 1: 4 ảnh trực quan
        st.subheader("1. Trực quan hóa Giai đoạn 1 (Phân vùng) & Giai đoạn 2 (Tiền xử lý - Grad-CAM)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(img_raw, caption="1. Ảnh đầu vào gốc", use_container_width=True)
        with c2:
            st.image(yolo_rgb, caption=f"2. Stage 1: YOLOv8-seg ({morph['count']} vùng)", use_container_width=True)
        with c3:
            st.image(img_processed, caption="3. Stage 2: CLAHE & Letterbox", use_container_width=True)
        with c4:
            if cam_image is not None:
                st.image(cam_image, caption=f"4. Stage 2: Grad-CAM ({cam_target})", use_container_width=True)

        # Hàng 2: Chỉ số định lượng hình thái từ Segmentation Mask (Tính năng 2)
        st.subheader("2. Chỉ số Định lượng Hình thái Khối u (Trích xuất từ YOLOv8-seg Mask)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Số vùng phát hiện", f"{morph['count']} vùng", f"Conf: {morph['max_conf']:.1f}%" if morph['detected'] else "0%")
        m2.metric("Tỷ lệ diện tích tổn thương", f"{morph['area_ratio']:.2f}%", "So với toàn khung ảnh")
        m3.metric("Kích thước khung bao", morph['bbox_size'], "Rộng × Cao (Pixel)")
        m4.metric("Chỉ số độ tròn (Circularity)", f"{morph['circularity']:.3f}", morph['shape_desc'])

        # Hàng 3: Kết luận phân loại & Biểu đồ
        st.subheader("3. Kết quả Tổng hợp Phân loại & Xuất Báo cáo")
        res_col1, res_col2 = st.columns([1.1, 1.4])
        
        with res_col1:
            if pred_idx == 2:
                st.error(f"### Stage 2 Kết luận: {pred_label}\n**Độ tin cậy phân loại:** {confidence:.2f}%")
            elif pred_idx == 1:
                st.warning(f"### Stage 2 Kết luận: {pred_label}\n**Độ tin cậy phân loại:** {confidence:.2f}%")
            else:
                st.success(f"### Stage 2 Kết luận: {pred_label}\n**Độ tin cậy phân loại:** {confidence:.2f}%")

            if model_choice == "Ensemble (Kết hợp cả 3 mô hình)":
                st.markdown("**Chi tiết bỏ phiếu từ 3 mô hình Stage 2:**")
                for m_name, p in probs_dict.items():
                    idx_m = int(np.argmax(p))
                    st.write(f"- **{m_name}:** {SHORT_NAMES[idx_m]} ({p[idx_m]*100:.1f}%)")

            # Tính năng 3: Nút tải Phiếu kết quả PNG
            report_bytes = build_diagnostic_report_image(
                uploaded_file.name, img_raw, yolo_rgb, img_processed, cam_image,
                morph, pred_label, confidence, final_probs, model_choice
            )
            st.download_button(
                label="📥 Tải xuống Phiếu kết quả chẩn đoán (.PNG)",
                data=report_bytes,
                file_name=f"Phieu_Chan_Doan_{os.path.splitext(uploaded_file.name)[0]}.png",
                mime="image/png",
                type="primary",
                use_container_width=True
            )

        with res_col2:
            fig = px.bar(
                x=final_probs * 100,
                y=CLASS_NAMES,
                orientation='h',
                text=[f"{p*100:.2f}%" for p in final_probs],
                labels={'x': 'Xác suất (%)', 'y': 'Phân lớp'},
                color=CLASS_NAMES,
                color_discrete_sequence=["#2ecc71", "#f39c12", "#e74c3c"]
            )
            fig.update_layout(
                title="Phân bố xác suất phân loại (Stage 2)",
                showlegend=False,
                xaxis_range=[0, 105],
                height=310
            )
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------
# TAB 2: ĐÁNH GIÁ HÀNG LOẠT & XUẤT CSV (TÍNH NĂNG 4)
# ------------------------------------------
with tab2:
    st.subheader("Chẩn đoán & Thống kê Hàng loạt Nhiều Ảnh")
    st.markdown("Chọn nhiều ảnh từ tập kiểm thử (`test`) để hệ thống tự động chạy qua cả 2 giai đoạn và xuất bảng tổng hợp.")
    
    batch_files = st.file_uploader(
        "Chọn danh sách ảnh MRI/X-quang...",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_up"
    )

    if batch_files:
        if st.button(f"🚀 Bắt đầu phân tích {len(batch_files)} ảnh", type="primary"):
            records = []
            progress_bar = st.progress(0)
            
            for idx, f in enumerate(batch_files):
                pil_img = Image.open(f).convert("RGB")
                raw_arr = np.array(pil_img)
                
                _, morph_b, _, _, _, final_probs_b, probs_dict_b = run_full_inference(
                    raw_arr, yolo_model, models_dict, preprocessor, conf_thresh, model_choice
                )
                
                p_idx = int(np.argmax(final_probs_b))
                records.append({
                    "Tên tệp ảnh": f.name,
                    "Stage 1 - Số vùng u": morph_b["count"],
                    "Stage 1 - Conf (%)": round(morph_b["max_conf"], 2),
                    "Diện tích u (%)": round(morph_b["area_ratio"], 2),
                    "Độ tròn (Circularity)": round(morph_b["circularity"], 3),
                    "Kết luận cuối cùng": SHORT_NAMES[p_idx],
                    "Độ tin cậy (%)": round(float(final_probs_b[p_idx]) * 100, 2),
                    "XS Normal (%)": round(float(final_probs_b[0]) * 100, 2),
                    "XS Benign (%)": round(float(final_probs_b[1]) * 100, 2),
                    "XS Malignant (%)": round(float(final_probs_b[2]) * 100, 2),
                    "DenseNet-121": SHORT_NAMES[int(np.argmax(probs_dict_b["DenseNet-121"]))],
                    "EfficientNetV2-S": SHORT_NAMES[int(np.argmax(probs_dict_b["EfficientNetV2-S"]))],
                    "Swin-Tiny": SHORT_NAMES[int(np.argmax(probs_dict_b["Swin-Tiny"]))]
                })
                progress_bar.progress((idx + 1) / len(batch_files))

            df_results = pd.DataFrame(records)
            st.success(f"Đã hoàn tất phân tích {len(batch_files)} ảnh!")

            # Thống kê nhanh
            s1, s2, s3 = st.columns(3)
            s1.metric("Tổng số ảnh", len(df_results))
            s2.metric("Ca nghi ngờ Ác tính (Malignant)", int((df_results["Kết luận cuối cùng"] == "Malignant").sum()))
            s3.metric("Ca U lành tính (Benign)", int((df_results["Kết luận cuối cùng"] == "Benign").sum()))

            st.dataframe(df_results, use_container_width=True)

            # Xuất file CSV (utf-8-sig để Excel mở tiếng Việt không bị lỗi font)
            csv_data = df_results.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📊 Tải xuống Bảng tổng hợp kết quả (.CSV / Excel)",
                data=csv_data,
                file_name=f"Thong_Ke_Chan_Doan_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                type="primary"
            )