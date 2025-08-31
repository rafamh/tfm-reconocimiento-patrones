import numpy as np
import tensorflow as tf
from .data_utils import augment_video_frames, extract_frames

class DataGenerator(tf.keras.utils.Sequence):
    'Genera datos por lotes para el entrenamiento en Keras'
    
    def __init__(self, video_paths, labels, batch_size, sequence_length, image_height, image_width, num_classes):
        self.video_paths = video_paths
        self.labels = labels
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.image_height = image_height
        self.image_width = image_width
        self.num_classes = num_classes
        self.on_epoch_end()

    def __len__(self):
        'Devuelve el número de lotes por época'
        return int(np.floor(len(self.video_paths) / self.batch_size))

    def __getitem__(self, index):
        'Genera un lote de datos'
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        video_paths_batch = [self.video_paths[k] for k in indexes]
        labels_batch = [self.labels[k] for k in indexes]
        X, y = self.__data_generation(video_paths_batch, labels_batch)
        return X, y

    def on_epoch_end(self):
        'Baraja los índices al final de cada época'
        self.indexes = np.arange(len(self.video_paths))
        np.random.shuffle(self.indexes)

    # En generator.py, mejora el método __data_generation
def __data_generation(self, video_paths_batch, labels_batch):
    'Genera los datos del lote con aumento de datos'
    X = np.empty((self.batch_size, self.sequence_length, self.image_height, self.image_width, 3))
    y = np.empty((self.batch_size), dtype=int)

    for i, video_path in enumerate(video_paths_batch):
        frames = extract_frames(video_path, self.sequence_length, self.image_height, self.image_width)
        
        if frames is not None:
            # Aplicar aumento de datos con un 50% de probabilidad
            if np.random.random() > 0.5:
                frames = augment_video_frames(frames)
            
            X[i,] = frames
            y[i] = labels_batch[i]
        else:
            # Manejo de errores más robusto
            print(f"Warning: No se pudieron extraer frames de {video_path}")
            X[i,] = np.zeros((self.sequence_length, self.image_height, self.image_width, 3))
            y[i] = 0

    return X, y