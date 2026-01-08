import cv2
import time
import psutil
import GPUtil
import uuid
import torch
import numpy as np
from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

# --- CONFIGURACIÓN ---
# Swin2SR x2 es más pesado que Real-ESRGAN, así que usamos x2 para que sea viable
# Modelo: caidas/swin2SR-classical-sr-x2-64
MODEL_NAME = "caidas/swin2SR-classical-sr-x2-64"
DISPOSITIVO = 'cuda' if torch.cuda.is_available() else 'cpu'
VIDEO_PATH = "/home/pablo/Documentos/Vision/Practica4/video_prueba.mp4"

print(f"--- INICIANDO SWIN2SR (Transformer V2) EN: {DISPOSITIVO.upper()} ---")

# 1. CARGAR MODELO (HuggingFace Transformers) [cite: 79]
# Esto descarga automáticamente el modelo actualizado
processor = Swin2SRImageProcessor.from_pretrained(MODEL_NAME)
model = Swin2SRForImageSuperResolution.from_pretrained(MODEL_NAME).to(DISPOSITIVO)

# 2. OBTENER MAC ADDRESS [cite: 100]
mac_num = hex(uuid.getnode()).replace('0x', '').upper()
mac = ':'.join(mac_num[i:i+2] for i in range(0, 11, 2))

# 3. VIDEO
cap = cv2.VideoCapture(VIDEO_PATH)

WINDOW_NAME = "Parte 1B: Swin2SR (SOTA Transformer)"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1024, 768)

print("Procesando... (Los Transformers son lentos pero de alta calidad)")

# Buffer para cálculo de FPS
prev_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Redimensionar entrada si es muy grande (Swin2SR consume mucha VRAM)
    # Recomendado: Bajar a 480p o 360p antes de procesar
    height, width = frame.shape[:2]
    if width > 640:
        frame = cv2.resize(frame, (640, int(height * 640 / width)))

    # 4. PREPROCESAMIENTO
    # Convertir BGR (OpenCV) a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(frame_rgb, return_tensors="pt").to(DISPOSITIVO)

    # 5. INFERENCIA (Super Resolución)
    start_compute = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 6. POSTPROCESAMIENTO
    output = outputs.reconstruction.data.squeeze().cpu().float().clamp_(0, 1).numpy()
    output = np.moveaxis(output, 0, -1) # De (C, H, W) a (H, W, C)
    output = (output * 255.0).round().astype(np.uint8)
    output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    # 7. CÁLCULO DE MÉTRICAS [cite: 98]
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time + 1e-9)
    prev_time = curr_time
    
    # 8. MONITOREO HARDWARE [cite: 97, 99]
    ram_usage = psutil.virtual_memory().percent
    gpu_load = 0
    gpu_mem = 0
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu_load = gpus[0].load * 100
            gpu_mem = gpus[0].memoryUsed
    except: pass

    # 9. INFORMACIÓN EN PANTALLA
    info = [
        f"Red: Swin2SR (Transformer)",
        f"Device: {DISPOSITIVO.upper()}",
        f"FPS: {fps:.2f}",
        f"GPU Load: {gpu_load:.1f}% | VRAM: {gpu_mem}MB",
        f"MAC: {mac}"
    ]

    # Dibujar sobre la imagen resultante
    y = 40
    for line in info:
        cv2.putText(output_bgr, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(output_bgr, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += 30

    cv2.imshow(WINDOW_NAME, output_bgr)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()