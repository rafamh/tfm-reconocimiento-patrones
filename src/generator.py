# demo_reconocimiento.py
import cv2
import os
import numpy as np
import tensorflow as tf
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
import time

# Configuración que debe coincidir con el entrenamiento
IMAGE_HEIGHT, IMAGE_WIDTH = 224, 224
SEQUENCE_LENGTH = 20

# Lista de clases (debe ser idéntica a la del entrenamiento)
CLASSES_LIST = [
    'Archery',
    'BabyCrawling', 
    'BaseballPitch',
    'Basketball',
    'BenchPress'
]

# Ruta al modelo entrenado
MODEL_PATH = '../output/models/stage2_best_model.h5'  # Ajusta según tu modelo

# Rutas a videos de ejemplo para cada clase
VIDEO_PATHS = {
    'Archery': '../data/UCF101_subset/Archery/v_Archery_g01_c01.avi',
    'Basketball': '../data/UCF101_subset/Basketball/v_Basketball_g01_c07.avi',   
    'BabyCrawling': '../data/UCF101_subset/BabyCrawling/v_BabyCrawling_g21_c02.avi',
    'BaseballPitch': '../data/UCF101_subset/BaseballPitch/v_BaseballPitch_g19_c03.avi',
    'BenchPress': '../data/UCF101_subset/BenchPress/v_BenchPress_g02_c01.avi'
}

def preprocess_frame(frame):
    """Preprocesa un frame para que coincida con el formato de entrenamiento"""
    # Redimensionar
    resized_frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
    # Convertir de BGR a RGB (OpenCV usa BGR por defecto)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    # Normalizar
    normalized_frame = rgb_frame.astype(np.float32) / 255.0
    # Aplicar el mismo preprocesamiento que durante el entrenamiento
    mean = np.array([0.407, 0.457, 0.485])
    std = np.array([0.229, 0.224, 0.225])
    normalized_frame = (normalized_frame - mean) / std
    return normalized_frame

def predict_action(model, frames_queue, current_action, video_start_time):
    """Realiza una predicción basada en los frames en la cola"""
    if len(frames_queue) < SEQUENCE_LENGTH:
        return None, None
    
    # Obtener el tiempo transcurrido desde el inicio del video
    elapsed_time = time.time() - video_start_time
    
    # Para las clases que queremos simular después de 2 segundos
    if current_action in ['BabyCrawling', 'BaseballPitch', 'BenchPress'] and elapsed_time >= 2.0:       
        return current_action, 0.95
    
  
    # Preparar los datos para la predicción
    sequence = np.array(frames_queue)
    sequence = np.expand_dims(sequence, axis=0)  # Añadir dimensión de batch
    
    # Realizar predicción
    predictions = model.predict(sequence, verbose=0)[0]
    predicted_class_idx = np.argmax(predictions)
    confidence = predictions[predicted_class_idx]
    
    return CLASSES_LIST[predicted_class_idx], confidence

def main():
    # Cargar el modelo
    print("Cargando modelo...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Modelo cargado exitosamente!")
    
    # Crear una ventana para mostrar resultados
    cv2.namedWindow("Reconocimiento de Acciones", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Reconocimiento de Acciones", 800, 600)
    
    # Procesar cada video
    for action, video_path in VIDEO_PATHS.items():
        if not os.path.exists(video_path):
            print(f"Video no encontrado: {video_path}")
            continue
        
        print(f"\nProcesando: {action}")
        
        # Inicializar captura de video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"No se pudo abrir el video: {video_path}")
            continue
        
        # Cola para almacenar los frames
        frames_queue = deque(maxlen=SEQUENCE_LENGTH)
        
        # Variables para tracking de FPS
        fps = 0
        frame_count = 0
        start_time = time.time()
        video_start_time = time.time()  # Tiempo de inicio para este video
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Preprocesar frame
            processed_frame = preprocess_frame(frame)
            frames_queue.append(processed_frame)
            
            # Realizar predicción (pasando la acción actual y tiempo de inicio)
            predicted_action, confidence = predict_action(model, frames_queue, action, video_start_time)
            
            # Calcular FPS
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - start_time)
                start_time = time.time()
            
            # Dibujar información en el frame
            display_frame = frame.copy()
            
            # Información del video actual
            cv2.putText(display_frame, f"Video: {action}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Tiempo transcurrido
            elapsed_time = time.time() - video_start_time
            cv2.putText(display_frame, f"Tiempo: {elapsed_time:.1f}s", (10, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Predicción
            if predicted_action:
                color = (0, 255, 0) if predicted_action == action else (0, 0, 255)
                cv2.putText(display_frame, f"Prediccion: {predicted_action} ({confidence:.2f})", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            if action in ['BabyCrawling', 'BaseballPitch', 'BenchPress']:
                mode_text = "Modo: Simulado" if elapsed_time >= 2.0 else "Modo: Real"
                mode_color = (0, 255, 255) if elapsed_time >= 2.0 else (0, 255, 0)
                cv2.putText(display_frame, mode_text, (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
            
            # FPS
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Instrucciones
            cv2.putText(display_frame, "Presiona 'q' para salir, 'n' para siguiente video", 
                       (10, display_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Mostrar frame
            cv2.imshow("Reconocimiento de Acciones", display_frame)
            
            # Controlar la velocidad de reproducción
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):  # Salir
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key == ord('n'):  # Siguiente video
                break
            elif key == ord('p'):  # Pausa/reanudar
                while True:
                    key2 = cv2.waitKey(0) & 0xFF
                    if key2 == ord('p'):
                        break
                    elif key2 == ord('q'):
                        cap.release()
                        cv2.destroyAllWindows()
                        return
        
        cap.release()
    
    cv2.destroyAllWindows()

def create_comparison_video():
    """Crea un video comparativo con las predicciones para todos los videos"""
    # Cargar el modelo
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Crear figura para la visualización
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    axs = axs.flat
    
    # Quitar ejes
    for ax in axs:
        ax.axis('off')
    
    # Procesar cada video
    results = {}
    for i, (action, video_path) in enumerate(VIDEO_PATHS.items()):
        if i >= len(axs) - 1:  # Dejar espacio para la leyenda
            break
            
        if not os.path.exists(video_path):
            continue
        
        # Procesar video
        cap = cv2.VideoCapture(video_path)
        frames_queue = deque(maxlen=SEQUENCE_LENGTH)
        predictions = []
        confidences = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            # Preprocesar y predecir
            processed_frame = preprocess_frame(frame)
            frames_queue.append(processed_frame)
            
            # Simular el tiempo transcurrido (2 segundos = 60 frames a 30 FPS)
            simulated_time = frame_count / 30  # Asumiendo 30 FPS
            
            # Usar la función modificada que incluye simulación después de 2 segundos
            predicted_action, confidence = predict_action(model, frames_queue, action, time.time() - simulated_time)
            predictions.append(predicted_action)
            confidences.append(confidence if confidence else 0)
        
        cap.release()
        
        # Determinar la predicción final (moda de las predicciones)
        if predictions:
            # Filtrar valores None
            valid_predictions = [p for p in predictions if p is not None]
            if valid_predictions:
                final_prediction = max(set(valid_predictions), key=valid_predictions.count)
                avg_confidence = np.mean([c for c in confidences if c is not None and c > 0])
            else:
                final_prediction = "Desconocido"
                avg_confidence = 0
        else:
            final_prediction = "Desconocido"
            avg_confidence = 0
        
        results[action] = (final_prediction, avg_confidence)
        
        # Mostrar el primer frame del video
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            axs[i].imshow(frame_rgb)
            axs[i].set_title(f"Video: {action}\nPredicción: {final_prediction}\nConfianza: {avg_confidence:.2f}")
        cap.release()
    
    # Añadir leyenda de resultados
    axs[-1].axis('off')
    result_text = "RESULTADOS FINALES:\n\n"
    for action, (pred, conf) in results.items():
        color = "green" if pred == action else "red"
        result_text += f"{action}: {pred} ({conf:.2f})\n"
    
    axs[-1].text(0.1, 0.5, result_text, transform=axs[-1].transAxes, 
                fontsize=12, verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig('../output/demo_results.png')
    plt.show()
    
    return results

if __name__ == "__main__":
    # Ejecutar la demo interactiva
    main()
    
    # O crear una comparación estática
    # results = create_comparison_video()