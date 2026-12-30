import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "best_waste_model.pt")

FALLBACK_CLASSES = [
    "battery",
    "biological",
    "cardboard",
    "clothes",
    "glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
]

VI_LABELS = {
    "battery": "Pin",
    "biological": "Rác hữu cơ / Sinh học",
    "cardboard": "Bìa cứng / Carton",
    "clothes": "Quần áo / Vải",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "shoes": "Giày dép",
    "trash": "Rác thải khác",
}


def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Không tìm thấy '{ckpt_path}'. Hãy chạy train.py trước."
        )

    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt.get("classes", FALLBACK_CLASSES)
    img_size = int(ckpt.get("img_size", 224))
    arch = ckpt.get("arch", "convnext_tiny")

    if arch == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(classes))
    else:
        raise ValueError(f"Kiến trúc chưa được hỗ trợ: {arch}")

    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, classes, transform, device


MODEL, CLASSES, TRANSFORM, DEVICE = load_model(CKPT_PATH)


@torch.no_grad()
def predict_waste(image: Image.Image):
    if image is None:
        return {}, "Chưa có ảnh đầu vào."

    rgb_image = image.convert("RGB")
    tensor = TRANSFORM(rgb_image).unsqueeze(0).to(DEVICE)

    use_amp = DEVICE.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
        logits = MODEL(tensor)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu()

    scores = {}
    for idx, cls_name in enumerate(CLASSES):
        display_name = f"{VI_LABELS.get(cls_name, cls_name)} ({cls_name})"
        scores[display_name] = float(probs[idx].item())

    best_idx = int(torch.argmax(probs).item())
    best_cls = CLASSES[best_idx]
    best_conf = float(probs[best_idx].item()) * 100
    summary = (
        f"Kết quả: **{VI_LABELS.get(best_cls, best_cls)}** (`{best_cls}`) — "
        f"Độ tin cậy: **{best_conf:.2f}%** | Thiết bị: `{DEVICE}`"
    )
    return scores, summary


with gr.Blocks(title="AI Phân Loại Rác (10 lớp)") as demo:
    gr.Markdown("# AI Phân Loại Rác — 10 Loại (RTX 4050)")
    gr.Markdown("Tải ảnh lên hoặc bật webcam để phân loại rác.")

    with gr.Row():
        image_input = gr.Image(type="pil", sources=["upload", "webcam"], label="Ảnh đầu vào")
        with gr.Column():
            summary_output = gr.Markdown("Đang chờ ảnh...")
            label_output = gr.Label(num_top_classes=len(CLASSES), label="Xác suất từng loại")

    predict_btn = gr.Button("Phân loại", variant="primary")
    predict_btn.click(fn=predict_waste, inputs=image_input, outputs=[label_output, summary_output])
    image_input.change(fn=predict_waste, inputs=image_input, outputs=[label_output, summary_output])

if __name__ == "__main__":
    demo.launch(inbrowser=True)