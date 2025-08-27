# prediccion_video.py

import cv2
import os
import numpy as np
import tensorflow as tf
from collections import deque
from tensorflow.keras.applications.resnet50 import preprocess_input

## ----------------------------------------------------------------
## 1. PARÁMETROS Y CONFIGURACIÓN
## ----------------------------------------------------------------

# Parámetros que DEBEN COINCIDIR con los del entrenamiento
IMAGE_HEIGHT, IMAGE_WIDTH = 224, 224
SEQUENCE_LENGTH = 20

# ¡IMPORTANTE! Lista de clases, debe ser la misma que usaste para entrenar.
CLASSES_LIST = [
    'Archery',
    'BabyCrawling',
    'BaseballPitch',
    'Basketball',
    'BenchPress'
]


# --- CÓDIGO NUEVO: Calcular la ruta raíz del proyecto ---
# __file__ es la ruta del script actual (src/prediccion_video.py)
# os.path.dirname() sube un nivel en la ruta.
# Hacemos esto dos veces para subir desde /src a la carpeta raíz del proyecto.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ---------------------------------------------------------

# Ruta al cerebro de nuestro detective (el modelo entrenado)
MODEL_PATH = os.path.join(PROJECT_ROOT, 'output', 'models', 'best_model.h5')
DATASET_DIR = os.path.join(PROJECT_ROOT, 'data', 'UCF101_subset')

VIDEO_TO_TEST_PATH = os.path.join(DATASET_DIR, 'Archery', 'v_Archery_g01_c01.avi') 
# -----------------------------

## ----------------------------------------------------------------
## 2. CARGAR EL MODELO Y PREPARAR TODO
## ----------------------------------------------------------------

print(f"Cargando el modelo: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("¡Modelo cargado!")

# "Memoria" temporal para almacenar los últimos 20 fotogramas.
frames_queue = deque(maxlen=SEQUENCE_LENGTH)


# Iniciar la captura de video desde un ARCHIVO, no desde la cámara.
video_capture = cv2.VideoCapture(VIDEO_TO_TEST_PATH)

# Verificar si el video se abrió correctamente
if not video_capture.isOpened():
    print(f"Error: No se pudo abrir el archivo de video en la ruta: {VIDEO_TO_TEST_PATH}")
    exit()
# -----------------------------

predicted_label_text = ""

## ----------------------------------------------------------------
## 3. BUCLE PRINCIPAL DE PREDICCIÓN
## ----------------------------------------------------------------

while True:
    # Leer un fotograma del video
    ret, frame = video_capture.read()

    # Si `ret` es False, significa que el video ha terminado.
    if not ret:
        break

    # 1. PREPARAR EL FOTOGRAMA PARA LA PREDICCIÓN
    resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
    normalized_frame = preprocess_input(resized_frame)
    frames_queue.append(normalized_frame)

    # 2. HACER UNA PREDICCIÓN (solo si tenemos suficientes fotogramas)
    if len(frames_queue) == SEQUENCE_LENGTH:
        sequence_to_predict = np.expand_dims(np.array(frames_queue), axis=0)
        predicted_probabilities = model.predict(sequence_to_predict, verbose=0)[0]
        predicted_label_index = np.argmax(predicted_probabilities)
        predicted_label_text = CLASSES_LIST[predicted_label_index]

    # 3. MOSTRAR EL RESULTADO EN PANTALLA
    cv2.putText(frame, predicted_label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow(f'Predicción en Video - {os.path.basename(VIDEO_TO_TEST_PATH)}', frame)

    # Esperar un poco entre fotogramas para que el video no se reproduzca demasiado rápido.
    # También permite salir con la tecla 'q'.
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

## ----------------------------------------------------------------
## 4. LIMPIEZA
## ----------------------------------------------------------------

video_capture.release()
cv2.destroyAllWindows()
print("Análisis de video completado.")