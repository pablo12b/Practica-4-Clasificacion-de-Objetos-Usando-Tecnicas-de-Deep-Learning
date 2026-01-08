import cv2
import time
import psutil
import GPUtil
import uuid
from ultralytics import YOLO

# 1. Configuración
# Cambia '0' (entero) por 'cpu' si quieres probar sin GPU
DEVICE = 'cpu'  # Usar entero 0 para la primera GPU, o string 'cpu'
MODEL_PATH = '/home/pablo/Documentos/Vision/Practica4/yolo11n.pt'
VIDEO_PATH = '/home/pablo/Documentos/Vision/Practica4/video_prueba.mp4'

print(f"Cargando modelo desde: {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

# [cite_start]Para MAC Address [cite: 100]
mac_num = hex(uuid.getnode()).replace('0x', '').upper()
mac = ':'.join(mac_num[i:i+2] for i in range(0, 11, 2))

cap = cv2.VideoCapture(VIDEO_PATH)

# --- CORRECCIÓN AQUÍ ---
# Definimos el nombre de la ventana en una variable
WINDOW_NAME = "Práctica 4-1 Parte 1B"
# Creamos la ventana UNA SOLA VEZ antes de entrar al bucle
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
# Opcional: Redimensionar la ventana si es muy grande (ej. 1280x720)
cv2.resizeWindow(WINDOW_NAME, 1280, 720) 
# -----------------------

print("Iniciando video... Presiona 'q' para salir.")

while cap.isOpened():
    start_time = time.time()
    success, frame = cap.read()
    if not success: break

    # 2. Inferencia
    # verbose=False evita llenar la consola
    results = model(frame, device=DEVICE, verbose=False)
    annotated_frame = results[0].plot()

    # [cite_start]3. Cálculo de Métricas (FPS) [cite: 98]
    # Añadimos una pequeña constante (1e-9) para evitar división por cero
    fps = 1.0 / (time.time() - start_time + 1e-9)
    
    # [cite_start]4. Monitoreo de Hardware [cite: 97, 99]
    ram_usage = psutil.virtual_memory().percent
    gpu_usage = 0
    vram_usage = 0
    
    # Intentamos obtener datos de GPU de forma segura
    try:
        gpus = GPUtil.getGPUs()
        if len(gpus) > 0:
            gpu = gpus[0]
            gpu_usage = gpu.load * 100
            vram_usage = gpu.memoryUsed
    except Exception:
        pass # Si falla GPUtil, seguimos sin romper el programa

    # 5. Overlay de Información
    # Convertimos DEVICE a string para mostrarlo
    dev_str = "GPU (CUDA)" if DEVICE == 0 else "CPU"
    
    info_text = [
        f"FPS: {fps:.2f}",
        f"Dispositivo: {dev_str}",
        f"RAM CPU: {ram_usage}%",
        f"GPU Carga: {gpu_usage:.1f}% | VRAM: {vram_usage}MB",
        f"MAC: {mac}"
    ]
    
    y0, dy = 30, 30
    for i, line in enumerate(info_text):
        y = y0 + i * dy
        # Fondo negro para el texto para que se lea mejor
        cv2.putText(annotated_frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 0, 0), 4) # Borde negro grueso
        cv2.putText(annotated_frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2) # Texto verde encima

    # --- USAR LA VENTANA CREADA PREVIAMENTE ---
    cv2.imshow(WINDOW_NAME, annotated_frame)
    
    # Control de salida
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()