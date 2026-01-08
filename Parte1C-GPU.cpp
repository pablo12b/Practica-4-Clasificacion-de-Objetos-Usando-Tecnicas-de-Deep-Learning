#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>
#include <chrono>

using namespace cv;
using namespace std;

int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    cout << "--- GPU OPTIMIZADA (Objetos reusables) ---" << endl;

    // 1. Verificar GPU
    if (cuda::getCudaEnabledDeviceCount() == 0) return -1;

    // 2. Cargar Secuencia
    string sequence_path = "/home/pablo/Documentos/Vision/Practica4/frames/frame_%04d.jpg";
    VideoCapture cap(sequence_path);
    if (!cap.isOpened()) {
        cerr << "ERROR: No se encuentran frames en: " << sequence_path << endl;
        return -1;
    }

    // Configurar ventana
    string win_name = "GPU RTX 3060 - Final";
    namedWindow(win_name, WINDOW_NORMAL);
    resizeWindow(win_name, 1024, 768);

    // --- PRE-UBICACIÓN DE MEMORIA (Optimización 1) ---
    Mat frame_cpu, result_cpu;
    cuda::GpuMat d_frame, d_gray, d_blur, d_morph, d_edges, d_hist;
    
    // Leemos el primer frame solo para saber el TIPO y TAMAÑO de imagen
    // Esto es necesario para crear los filtros antes del bucle.
    cap >> frame_cpu;
    if (frame_cpu.empty()) return -1;
    
    // Subimos el primer frame para inicializar d_frame y d_gray
    d_frame.upload(frame_cpu);
    cuda::cvtColor(d_frame, d_gray, COLOR_BGR2GRAY);

    // --- CREACIÓN DE FILTROS FUERA DEL BUCLE (Optimización 2 - CRÍTICA) ---
    // Aquí es donde ganamos velocidad. Creamos las herramientas una sola vez.
    
    // 1. Filtro Gaussiano (Usamos 31x31 para que la GPU trabaje de verdad)
    Ptr<cuda::Filter> gaussian = cuda::createGaussianFilter(d_gray.type(), d_gray.type(), Size(31, 31), 1.5);
    
    // 2. Filtro Morfológico
    Mat element = getStructuringElement(MORPH_RECT, Size(3, 3));
    Ptr<cuda::Filter> dilate = cuda::createMorphologyFilter(MORPH_DILATE, d_gray.type(), element);
    
    // 3. Canny Edge Detector
    Ptr<cuda::CannyEdgeDetector> canny = cuda::createCannyEdgeDetector(50, 150);

    // Reiniciamos el video al principio
    cap.set(CAP_PROP_POS_FRAMES, 0);
    
    int frame_counter = 0;

    cout << "Iniciando bucle de alto rendimiento..." << endl;

    while (true) {
        auto start = chrono::high_resolution_clock::now();

        cap >> frame_cpu;
        if (frame_cpu.empty()) break;

        // ============================================================
        //                PIPELINE GPU (Solo ejecución)
        // ============================================================
        
        d_frame.upload(frame_cpu);                 // 1. Upload
        cuda::cvtColor(d_frame, d_gray, COLOR_BGR2GRAY); // 2. Gray

        // BUCLE DE ESTRÉS (50 iteraciones)
        // Ahora sí es rápido porque 'gaussian' ya está creado
        for(int i = 0; i < 50; i++) {
            gaussian->apply(d_gray, d_blur);       // 3. Gaussian (x50)
        }

        dilate->apply(d_blur, d_morph);            // 4. Morph
        cuda::equalizeHist(d_gray, d_hist);        // 5. Histograma
        canny->detect(d_blur, d_edges);            // 6. Canny

        d_edges.download(result_cpu);              // 7. Download

        // ============================================================

        auto end = chrono::high_resolution_clock::now();
        chrono::duration<double> elapsed = end - start;
        double fps = 1.0 / (elapsed.count() + 1e-9);

        // Visualización (1 de cada 30 frames)
        frame_counter++;
        if (frame_counter % 30 == 0) {
            putText(result_cpu, "GPU FPS: " + to_string(int(fps)), Point(10, 50), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
            imshow(win_name, result_cpu);
            if (waitKey(1) == 27) break;
        }
        
        if (frame_counter % 100 == 0) {
            cout << "FPS Actual: " << fps << endl;
        }
    }

    return 0;
}