import sys
sys.path.insert(0, "/home/pablo/aplicaciones/Librerias/opencv/opencvi/lib/python3.12/site-packages")
import cv2
import time
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
MODELO_PATH = '/home/pablo/Documentos/Vision/Practica4/best.pt'  # Asegúrate de que el archivo esté junto a este script
CONFIDENCIA = 0.5        # Qué tan seguro debe estar para mostrar algo
DISPOSITIVO = '0'      # Cambia a 0 si tienes tarjeta gráfica NVIDIA en la laptop
# ---------------------

print(f"Cargando modelo: {MODELO_PATH}...")
model = YOLO(MODELO_PATH)

# Iniciar Webcam (0 suele ser la webcam integrada)
cap = cv2.VideoCapture(0)

# Configurar resolución (opcional, para que vaya más fluido)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Iniciando video. Presiona 'q' para salir.")
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. INFERENCIA (Detectar y Segmentar)
    # verbose=False evita que llene la consola de texto
    results = model.predict(frame, conf=CONFIDENCIA, device=DISPOSITIVO, verbose=False)

    # 2. DIBUJAR RESULTADOS
    # plot() dibuja las cajas y las máscaras automáticamente
    annotated_frame = results[0].plot()

    # 3. CALCULAR FPS (Rendimiento)
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Escribir FPS en la pantalla
    cv2.putText(annotated_frame, f"FPS: {int(fps)} ({DISPOSITIVO})", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Mostrar imagen
    cv2.imshow("Segmentacion en Vivo - Grupo 4", annotated_frame)

    # Salir con tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()