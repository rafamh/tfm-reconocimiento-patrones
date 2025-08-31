import os
import numpy as np
from sklearn.model_selection import KFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from .data_utils import get_video_paths_and_labels
from .generator import DataGenerator
from .model_utils import create_action_recognition_model

def run_cross_validation(dataset_dir, output_dir, specific_classes=None, 
                        n_splits=5, epochs_per_fold=15, **model_params):
    """
    Ejecuta validación cruzada k-fold
    
    Args:
        dataset_dir: Directorio del dataset
        output_dir: Directorio para guardar resultados
        specific_classes: Lista de clases específicas
        n_splits: Número de folds
        epochs_per_fold: Épocas por fold
        **model_params: Parámetros para create_action_recognition_model
    """
    # Obtener paths y labels
    video_paths, labels, classes_list = get_video_paths_and_labels(
        dataset_dir, specific_classes
    )
    
    # Convertir a arrays numpy
    video_paths = np.array(video_paths)
    labels = np.array(labels)
    
    # Inicializar KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Almacenar resultados
    results = []
    
    fold = 1
    for train_index, val_index in kf.split(video_paths):
        print(f"\n=== ENTRENANDO FOLD {fold}/{n_splits} ===")
        
        # Dividir datos
        paths_train, paths_val = video_paths[train_index], video_paths[val_index]
        labels_train, labels_val = labels[train_index], labels[val_index]
        
        # Calcular pesos de clases para este fold
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(labels_train),
            y=labels_train
        )
        class_weights = dict(enumerate(class_weights))
        
        # Crear generadores
        train_generator = DataGenerator(
            paths_train, labels_train, 
            batch_size=model_params.get('batch_size', 8),
            sequence_length=model_params.get('sequence_length', 20),
            image_height=model_params.get('image_height', 224),
            image_width=model_params.get('image_width', 224),
            num_classes=len(classes_list)
        )
        
        val_generator = DataGenerator(
            paths_val, labels_val,
            batch_size=model_params.get('batch_size', 8),
            sequence_length=model_params.get('sequence_length', 20),
            image_height=model_params.get('image_height', 224),
            image_width=model_params.get('image_width', 224),
            num_classes=len(classes_list)
        )
        
        # Crear modelo
        model = create_action_recognition_model(
            sequence_length=model_params.get('sequence_length', 20),
            image_height=model_params.get('image_height', 224),
            image_width=model_params.get('image_width', 224),
            num_classes=len(classes_list),
            **model_params
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, verbose=1),
            ModelCheckpoint(
                os.path.join(output_dir, f'model_fold_{fold}.h5'),
                monitor='val_loss', save_best_only=True, verbose=1
            )
        ]
        
        # Entrenar modelo
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs_per_fold,
            callbacks=callbacks,
            class_weight=class_weights
        )
        
        # Evaluar modelo
        eval_result = model.evaluate(val_generator)
        results.append(eval_result)
        
        print(f"Resultados Fold {fold}: {eval_result}")
        
        fold += 1
    
    # Calcular resultados promedio
    avg_results = np.mean(results, axis=0)
    print(f"\n=== RESULTADOS PROMEDIO {n_splits}-FOLD CV ===")
    print(f"Pérdida: {avg_results[0]:.4f}")
    print(f"Precisión: {avg_results[1]:.4f}")
    
    return results, avg_results