# Práctica 4: Visión por Computadora y Deep Learning

Este repositorio contiene el desarrollo de la Práctica 4, dividida en tres partes principales que abarcan desde el entrenamiento de modelos de Deep Learning hasta la optimización de procesamiento de imágenes en GPU con C++.

## Estructura del Proyecto

### Parte 1A: Entrenamiento y Segmentación de Objetos
En esta sección se abordó el entrenamiento de un modelo YOLOv11 para la detección y segmentación de manos, así como su puesta en marcha en tiempo real.

- **`Parte1A-Entrenamiento.ipynb`**: Notebook de Google Colab utilizado para entrenar el modelo.
    - Se utiliza el dataset "Hands" de Roboflow.
    - Entrenamiento del modelo `yolo11n-seg.pt` durante 50 épocas.
    - Exportación del modelo entrenado (`best.pt`) para su uso local.
- **`Parte1A-PruebaModelo.py`**: Script de Python para probar el modelo entrenado en tiempo real usando la webcam.
    - Carga el modelo `best.pt`.
    - Realiza inferencia frame a frame.
    - Muestra los resultados de segmentación y los FPS en pantalla.

### Parte 1B: Inferencia y Monitoreo de Hardware
Esta parte se centra en la ejecución de modelos de Deep Learning sobre video, con un énfasis en el monitoreo del consumo de recursos del sistema.

- **`Parte1B.py`**: Script que procesa un video (`video_prueba.mp4`) utilizando YOLO.
    - Muestra métricas de rendimiento en tiempo real sobre el video:
        - **FPS**: Cuadros por segundo procesados.
        - **Dispositivo**: Indica si se usa CPU o GPU (CUDA).
        - **RAM %**: Uso de memoria RAM del sistema.
        - **GPU/VRAM**: Carga de la GPU y memoria de video utilizada (si está disponible).
        - **MAC Address**: Identificador único del equipo.
- **`Parte1B_SR_Swin2SR.py`**: Variante del script anterior con una configuración de dispositivo ligeramente diferente, pero con la misma funcionalidad de monitoreo.

### Parte 1C: Comparación de Rendimiento CPU vs GPU (C++)
Esta sección demuestra la aceleración por hardware implementando el mismo pipeline de procesamiento de imágenes en CPU y en GPU utilizando OpenCV y CUDA.

El pipeline de procesamiento incluye:
1. Conversión a escala de grises.
2. **Desenfoque Gaussiano Intenso** (50 iteraciones para estresar el procesador).
3. Operaciones morfológicas (Dilatación).
4. Ecualización de histograma.
5. Detección de bordes (Canny).

- **`Parte1C-CPU.cpp`**: Implementación estándar secuencial (`cv::Mat`).
    - Ejecuta el pipeline utilizando solo la CPU.
    - Debido a la carga computacional (bucle de 50 gaussianos), el rendimiento es bajo.
- **`Parte1C-GPU.cpp`**: Implementación optimizada con CUDA (`cv::cuda::GpuMat`).
    - Utiliza filtros pre-asignados (`cv::cuda::createGaussianFilter`, etc.) para maximizar la eficiencia.
    - Realiza todo el procesamiento en la memoria de la GPU, minimizando transferencias entre Host y Device.
    - Logra un rendimiento significativamente superior (FPS mucho más altos) comparado con la versión de CPU.

---
**Curso**: Visión por Computadora
**Grupo**: 4
