import os
import json
from datetime import datetime
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint, 
                                      ReduceLROnPlateau, TensorBoard)

def setup_training(output_dir, experiment_name):
    """
    Configura directorios y callbacks para el entrenamiento
    """
    # Crear directorios
    model_dir = os.path.join(output_dir, 'models', experiment_name)
    log_dir = os.path.join(output_dir, 'logs', experiment_name)
    plot_dir = os.path.join(output_dir, 'plots', experiment_name)
    
    for directory in [model_dir, log_dir, plot_dir]:
        os.makedirs(directory, exist_ok=True)
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=7, verbose=1, restore_best_weights=True),
        ModelCheckpoint(
            os.path.join(model_dir, 'best_model.h5'),
            monitor='val_loss', save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
        TensorBoard(log_dir=log_dir)
    ]
    
    return callbacks, model_dir, log_dir, plot_dir

def save_training_config(config, output_path):
    """
    Guarda la configuración del entrenamiento
    """
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=4)

def train_model(model, train_generator, val_generator, callbacks, epochs=50):
    """
    Entrena el modelo con los generadores proporcionados
    """
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    return history