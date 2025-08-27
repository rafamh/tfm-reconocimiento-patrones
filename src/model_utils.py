# Archivo: src/model_utils.py (Versión Corregida)

import os
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.layers import Input, Dense, Flatten, TimeDistributed, LSTM
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50

def create_action_recognition_model(sequence_length, image_height, image_width, num_classes):
    """
    Crea, compila y devuelve el modelo híbrido CNN-RNN para reconocimiento de acciones.
    Esta versión es más explícita para evitar errores de shape con TimeDistributed.
    """
    # --- CAMBIOS PRINCIPALES AQUÍ ---

    # 1. Definir la forma de entrada para UN SOLO fotograma.
    frame_input_shape = (image_height, image_width, 3)

    # 2. Instanciar ResNet50 SIN un `input_shape` específico todavía.
    resnet_base = ResNet50(include_top=False, weights='imagenet')
    resnet_base.trainable = False

    # 3. Construir un "sub-modelo" explícito que se encargue de un solo fotograma.
    #    Esto crea un grafo de capas limpio y sin ambigüedades.
    frame_input = Input(shape=frame_input_shape)
    frame_features = resnet_base(frame_input)
    # Creamos el sub-modelo extractor de características.
    feature_extractor = Model(inputs=frame_input, outputs=frame_features, name="feature_extractor")

    # 4. Ahora, construimos el modelo principal que maneja secuencias de video.
    video_input = Input(shape=(sequence_length, image_height, image_width, 3))
    
    # 5. Envolvemos nuestro "sub-modelo" con TimeDistributed. Esto es más estable.
    time_distributed_features = TimeDistributed(feature_extractor)(video_input)
    
    # --- FIN DE LOS CAMBIOS PRINCIPALES ---

    # El resto del modelo sigue igual.
    flattened_features = TimeDistributed(Flatten())(time_distributed_features)
    lstm_output = LSTM(units=128, dropout=0.4, recurrent_dropout=0.4)(flattened_features)
    output = Dense(num_classes, activation='softmax')(lstm_output)
    
    model = Model(inputs=video_input, outputs=output)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='Adam', metrics=['accuracy'])
    
    return model

def plot_training_history(history, output_dir):
    """
    Grafica la precisión y la pérdida del entrenamiento y la validación.
    Guarda el gráfico en la carpeta de salida.
    """
    # Esta función no necesita cambios.
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Precisión de Entrenamiento')
    plt.plot(history.history['val_accuracy'], label='Precisión de Validación')
    plt.title('Precisión del Modelo')
    plt.xlabel('Época')
    plt.ylabel('Precisión')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Pérdida de Entrenamiento')
    plt.plot(history.history['val_loss'], label='Pérdida de Validación')
    plt.title('Pérdida del Modelo')
    plt.xlabel('Época')
    plt.ylabel('Pérdida')
    plt.legend()
    
    plot_path = os.path.join(output_dir, 'plots', 'training_history.png')
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path)
    plt.show()