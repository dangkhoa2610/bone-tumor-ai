# 🦴 Hệ thống Hỗ trợ Chẩn đoán Ung thư Xương 2 Giai đoạn (AI Bone Tumor Diagnosis)

Hệ thống ứng dụng Học sâu (Deep Learning) hoạt động theo kiến trúc **2 giai đoạn nối tiếp (Two-Stage Cascade Pipeline)** giúp tự động phát hiện, phân vùng tổn thương và phân loại u xương từ ảnh X-quang / MRI, đồng thời cung cấp bản đồ nhiệt giải thích trực quan cho bác sĩ và người nghiên cứu tham khảo.

## 🧠 Kiến trúc mô hình AI

1. **Giai đoạn 1 — Phát hiện & Phân vùng (`YOLOv8-seg`)**
   - Định vị vùng nghi ngờ tổn thương và tạo mặt nạ phân vùng đa giác (*Instance Segmentation*).
   - Trích xuất các chỉ số hình thái học định lượng: tỷ lệ diện tích tổn thương (%), kích thước khung bao (pixel) và chỉ số độ tròn (*Circularity*).

2. **Giai đoạn 2 — Phân loại bệnh lý (`Ensemble Learning` + `Grad-CAM`)**
   - Tiền xử lý tăng cường tương phản cục bộ bằng **CLAHE** (không gian màu LAB) và **Letterbox Resize** (`224 × 224 px`).
   - Kết hợp 3 kiến trúc (**Soft Voting Ensemble**): **DenseNet-121**, **EfficientNetV2-S** và **Swin-Tiny** để phân loại 3 lớp: *Normal* (Bình thường), *Benign* (U lành tính) và *Malignant* (U ác tính).
   - Tích hợp **Grad-CAM** sinh bản đồ nhiệt vùng chú ý, giúp minh bạch hóa quyết định của mô hình.

## ✨ Tính năng chính của ứng dụng (`app.py`)
- **Chẩn đoán đơn lẻ:** Hiển thị 4 khung ảnh song song (*Ảnh gốc → YOLOv8-seg → CLAHE → Grad-CAM*), chỉ số hình thái, biểu đồ xác suất và xuất **Phiếu kết quả chẩn đoán (`.PNG`)**.
- **Đánh giá hàng loạt (Batch Inference):** Phân tích nhiều ảnh cùng lúc và xuất bảng thống kê **`.CSV`** chuẩn tiếng Việt (UTF-8-SIG).

## ⚠️ Lưu ý
> Hệ thống được xây dựng phục vụ mục đích nghiên cứu học thuật (Đồ án Nghiên cứu 2 – Trường Đại học Nam Cần Thơ) và chỉ đóng vai trò hỗ trợ tham khảo, **không thay thế** chẩn đoán lâm sàng cuối cùng của bác sĩ chuyên khoa.