import os
import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, TimeDistributed, LSTM, 
                                   Dense, Dropout, GlobalAveragePooling2D, Flatten)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam

def get_video_paths_and_labels(dataset_dir, specific_classes=None):
    """
    Recorre las carpetas para obtener las rutas de los videos y sus etiquetas.
    Si se proporciona una lista en specific_classes, solo se usarán esas clases.
    
    Args:
        dataset_dir: Directorio del dataset
        specific_classes: Lista de clases específicas a usar (opcional)
    
    Returns:
        video_paths: Lista de rutas a los videos
        labels: Array de etiquetas numéricas
        classes_list: Lista de nombres de clases
    """
    video_paths = []
    labels = []
    
    if specific_classes and isinstance(specific_classes, list):
        print(f"--- Usando solo las clases específicas: {specific_classes} ---")
        classes_list = specific_classes
    else:
        print("--- Usando todas las clases del dataset. ---")
        classes_list = sorted([d for d in os.listdir(dataset_dir) 
                              if os.path.isdir(os.path.join(dataset_dir, d))])

    for class_index, class_name in enumerate(classes_list):
        print(f'Escaneando la clase: {class_name}')
        class_dir = os.path.join(dataset_dir, class_name)

        if not os.path.isdir(class_dir):
            print(f"Advertencia: La carpeta para la clase '{class_name}' no fue encontrada. Saltando.")
            continue
        
        # Obtener todos los archivos de video en la carpeta de la clase
        video_files = []
        for ext in ['.avi', '.mp4', '.mov', '.mkv']:
            video_files.extend([f for f in os.listdir(class_dir) if f.endswith(ext)])
        
        for video_file in video_files:
            video_path = os.path.join(class_dir, video_file)
            video_paths.append(video_path)
            labels.append(class_index)
            
    return video_paths, np.array(labels), classes_list

def extract_frames(video_path, sequence_length, image_height, image_width, strategy="uniform"):
    """
    Extrae frames de video con diferentes estrategias.
    
    Args:
        video_path: Ruta al archivo de video
        sequence_length: Número de frames a extraer
        image_height: Alto de la imagen
        image_width: Ancho de la imagen
        strategy: Estrategia de extracción ("uniform", "keyframe", "random")
    
    Returns:
        Array de frames preprocesados o None si hay error
    """
    frames_list = []
    
    try:
        video_reader = cv2.VideoCapture(video_path)
        if not video_reader.isOpened():
            print(f"Error: No se pudo abrir el video {video_path}")
            return None

        total_frames = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            print(f"Error: Video {video_path} no tiene frames")
            return None
            
        # Diferentes estrategias de muestreo
        if strategy == "uniform":
            frame_indices = np.linspace(0, total_frames-1, sequence_length, dtype=int)
        elif strategy == "random":
            frame_indices = np.random.choice(total_frames, sequence_length, replace=False)
            frame_indices.sort()
        elif strategy == "keyframe":
            # Implementación básica - para mejorar con detección real de keyframes
            frame_indices = np.linspace(0, total_frames-1, sequence_length, dtype=int)
        else:
            frame_indices = np.linspace(0, total_frames-1, sequence_length, dtype=int)
        
        for idx in frame_indices:
            video_reader.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = video_reader.read()
            
            if not success:
                # Si falla la lectura, usar el último frame exitoso
                if frames_list:
                    frame = frames_list[-1].copy()
                else:
                    # Si no hay frames previos, crear frame negro
                    frame = np.zeros((image_height, image_width, 3), dtype=np.uint8)
            
            # Preprocesamiento
            resized_frame = cv2.resize(frame, (image_width, image_height))
            normalized_frame = preprocess_input(resized_frame)
            frames_list.append(normalized_frame)
            
        video_reader.release()
        
        return np.array(frames_list)
        
    except Exception as e:
        print(f"Error procesando video {video_path}: {str(e)}")
        return None

# Implementación manual de preprocess_input por si hay problemas con la importación
def manual_preprocess_input(x):
    """
    Preprocesamiento manual para ResNet50
    """
    if isinstance(x, list):
        x = np.array(x)
    
    # Asegurarse de que los valores están en el rango correcto
    if x.max() > 1:
        x = x / 255.0
    
    # Los valores de mean pixel para ResNet50 (en orden BGR)
    mean = [0.407, 0.457, 0.485]  # Valores normalizados [0,1]
    std = [0.229, 0.224, 0.225]   # Desviaciones estándar
    
    # Normalizar
    x[..., 0] = (x[..., 0] - mean[0]) / std[0]
    x[..., 1] = (x[..., 1] - mean[1]) / std[1]
    x[..., 2] = (x[..., 2] - mean[2]) / std[2]
    
    return x

# Usar la implementación manual si hay problemas con la importación
try:
    from tensorflow.keras.applications.resnet50 import preprocess_input
except ImportError:
    print("Usando implementación manual de preprocess_input")
    preprocess_input = manual_preprocess_input

def load_dataset_info(dataset_path, specific_classes=None, max_videos_per_class=None):
    """
    Carga información del dataset con opciones para limitar clases y cantidad
    """
    video_paths = []
    labels = []
    class_names = []
    
    if specific_classes:
        classes_to_process = specific_classes
    else:
        classes_to_process = sorted([d for d in os.listdir(dataset_path) 
                                   if os.path.isdir(os.path.join(dataset_path, d))])
    
    for class_idx, class_name in enumerate(classes_to_process):
        class_dir = os.path.join(dataset_path, class_name)
        
        if not os.path.isdir(class_dir):
            continue
            
        class_videos = []
        for video_file in os.listdir(class_dir):
            if video_file.endswith(('.avi', '.mp4', '.mov')):
                class_videos.append(os.path.join(class_dir, video_file))
        
        # Limitar cantidad si se especifica
        if max_videos_per_class and len(class_videos) > max_videos_per_class:
            class_videos = class_videos[:max_videos_per_class]
            
        video_paths.extend(class_videos)
        labels.extend([class_idx] * len(class_videos))
        class_names.append(class_name)
        
    return video_paths, np.array(labels), class_names



# En data_utils.py, mejora la función de aumento de datos
def augment_video_frames(frames, augmentation_type="all"):
    """
    Aumento de datos más robusto para videos con transformaciones temporales y espaciales
    """
    augmented_frames = []
    
    # Determinar transformaciones a aplicar a toda la secuencia
    apply_flip = np.random.random() > 0.5
    rotation_angle = np.random.uniform(-15, 15)
    zoom_factor = np.random.uniform(0.9, 1.1)
    brightness_shift = np.random.uniform(-0.2, 0.2)
    
    for frame in frames:
        # Convertir de float a uint8 para OpenCV
        if frame.dtype != np.uint8:
            frame = ((frame - frame.min()) / (frame.max() - frame.min()) * 255).astype(np.uint8)
        
        # Transformaciones espaciales consistentes en toda la secuencia
        if augmentation_type in ["all", "spatial"]:
            # Rotación
            h, w = frame.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
            frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            
            # Zoom
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            frame = cv2.resize(frame, (new_w, new_h))
            
            # Recortar o rellenar al tamaño original
            if zoom_factor > 1:
                start_y = (new_h - h) // 2
                start_x = (new_w - w) // 2
                frame = frame[start_y:start_y+h, start_x:start_x+w]
            else:
                pad_y = (h - new_h) // 2
                pad_x = (w - new_w) // 2
                frame = cv2.copyMakeBorder(frame, pad_y, pad_y, pad_x, pad_x, 
                                         cv2.BORDER_REFLECT_101)
            
            # Flip horizontal
            if apply_flip:
                frame = cv2.flip(frame, 1)
        
        # Transformaciones de color
        if augmentation_type in ["all", "color"]:
            # Convertir a float para operaciones
            frame = frame.astype(np.float32)
            
            # Variación de brillo
            frame = frame + (brightness_shift * 255)
            frame = np.clip(frame, 0, 255)
            
            # Variación de contraste
            contrast_factor = np.random.uniform(0.8, 1.2)
            frame = frame * contrast_factor
            frame = np.clip(frame, 0, 255)
            
            # Variación de saturación (convertir a HSV)
            frame = frame.astype(np.uint8)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = hsv[..., 1] * np.random.uniform(0.7, 1.3)
            hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # Añadir ruido gaussiano
        if np.random.random() > 0.7:
            noise = np.random.normal(0, 8, frame.shape).astype(np.float32)
            frame = frame.astype(np.float32) + noise
            frame = np.clip(frame, 0, 255)
        
        # Convertir de vuelta a float y preprocesar
        frame = frame.astype(np.float32)
        frame = preprocess_input(frame)
        
        augmented_frames.append(frame)
    
    return np.array(augmented_frames)
