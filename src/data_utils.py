import os
import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input

def frames_extraction(video_path, sequence_length, image_height, image_width):
    """
    Extrae un número fijo de fotogramas (sequence_length) de un video,
    los redimensiona y los preprocesa para el modelo.
    """
    frames_list = []
    video_reader = cv2.VideoCapture(video_path)
    if not video_reader.isOpened():
        print(f"Error: No se pudo abrir el video {video_path}")
        return None

    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_frames_window = max(int(video_frames_count / sequence_length), 1)

    for frame_counter in range(sequence_length):
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        success, frame = video_reader.read()
        if not success:
            break

        resized_frame = cv2.resize(frame, (image_height, image_width))
        normalized_frame = preprocess_input(resized_frame)
        frames_list.append(normalized_frame)

    video_reader.release()
    
    # Si no se extrajeron suficientes fotogramas, duplicar el último
    if len(frames_list) < sequence_length:
        if not frames_list: # Si la lista está vacía
            return None
        for _ in range(sequence_length - len(frames_list)):
            frames_list.append(frames_list[-1])

    return np.array(frames_list)


def get_video_paths_and_labels(dataset_dir, specific_classes=None):
    """
    Recorre las carpetas para obtener las rutas de los videos y sus etiquetas.
    Si se proporciona una lista en specific_classes, solo se usarán esas clases.
    """
    video_paths = []
    labels = []
    
    if specific_classes and isinstance(specific_classes, list):
        print(f"--- Usando solo las clases específicas: {specific_classes} ---")
        classes_list = specific_classes
    else:
        print("--- Usando todas las clases del dataset. ---")
        classes_list = sorted(os.listdir(dataset_dir))

    for class_index, class_name in enumerate(classes_list):
        print(f'Escaneando la clase: {class_name}')
        class_dir = os.path.join(dataset_dir, class_name)

        if not os.path.isdir(class_dir):
            print(f"Advertencia: La carpeta para la clase '{class_name}' no fue encontrada. Saltando.")
            continue
        
        for file_name in os.listdir(class_dir):
            video_file_path = os.path.join(class_dir, file_name)
            video_paths.append(video_file_path)
            labels.append(class_index)
            
    return video_paths, np.array(labels), classes_list