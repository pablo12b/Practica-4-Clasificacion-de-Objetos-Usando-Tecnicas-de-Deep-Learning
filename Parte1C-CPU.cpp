#include <iostream>
#include <opencv2/opencv.hpp>
#include <chrono>

using namespace cv;
using namespace std;

int main() {
    cout << "--- INICIANDO PROCESAMIENTO EN CPU (PARA COMPARAR) ---" << endl;

    // Ruta a la secuencia de imagenes (La misma que en GPU)
    string sequence_path = "/home/pablo/Documentos/Vision/Practica4/frames/frame_%04d.jpg";
    VideoCapture cap(sequence_path);

    if (!cap.isOpened()) {
        cerr << "ERROR: No se pudieron leer las imágenes." << endl;
        return -1;
    }

    // Ventana
    string win_name = "Resultado CPU (Lento)";
    namedWindow(win_name, WINDOW_NORMAL);
    resizeWindow(win_name, 1024, 768);

    Mat frame, gray, blurred, edges, hist_eq;
    Mat element = getStructuringElement(MORPH_RECT, Size(3, 3));

    while (true) {
        auto start = chrono::high_resolution_clock::now(); // Iniciar cronómetro

        cap >> frame;
        if (frame.empty()) break;

        // --- PIPELINE CPU (Línea por línea convencional) ---
        
        // 1. Convertir a Gris
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        // 2. Gaussian Blur (ESTRÉS INTENSO: 50 veces)
        // La CPU tiene que hacer esto secuencialmente. SUS FPS VAN A CAER A PICADA (ej. 2 o 3 FPS).
        for(int i = 0; i < 50; i++) {
            GaussianBlur(gray, blurred, Size(31, 31), 1.5);
        }

        // 3. Morfología
        morphologyEx(blurred, blurred, MORPH_DILATE, element);

        // 4. Ecualización
        equalizeHist(gray, hist_eq);

        // 5. Canny
        Canny(blurred, edges, 50, 150);

        // ---------------------------------------------------

        auto end = chrono::high_resolution_clock::now();
        chrono::duration<double> elapsed = end - start;
        double fps = 1.0 / elapsed.count();

        // Mostrar FPS en la imagen
        putText(edges, "CPU FPS: " + to_string(int(fps)), Point(10, 50), FONT_HERSHEY_SIMPLEX, 1, Scalar(255), 2);
        
        imshow(win_name, edges);
        if (waitKey(30) == 27) break;
    }
    return 0;
}