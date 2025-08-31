import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix

def plot_training_history(history, output_dir=None):
    """
    Grafica la precisión y pérdida del entrenamiento y validación
    
    Args:
        history: Objeto History retornado por model.fit()
        output_dir: Directorio donde guardar las gráficas (opcional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Gráfica de precisión
    ax1.plot(history.history['accuracy'], label='Precisión Entrenamiento')
    ax1.plot(history.history['val_accuracy'], label='Precisión Validación')
    ax1.set_title('Precisión del Modelo')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Precisión')
    ax1.legend()
    
    # Gráfica de pérdida
    ax2.plot(history.history['loss'], label='Pérdida Entrenamiento')
    ax2.plot(history.history['val_loss'], label='Pérdida Validación')
    ax2.set_title('Pérdida del Modelo')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Pérdida')
    ax2.legend()
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'training_history.png'))
    
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names, output_dir=None, normalize=True):
    """
    Grafica y guarda la matriz de confusión
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Lista de nombres de clases
        output_dir: Directorio donde guardar la gráfica (opcional)
        normalize: Si se normalizan los valores para mostrar porcentajes
    """
    # Calcular matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Matriz de Confusión Normalizada'
    else:
        fmt = 'd'
        title = 'Matriz de Confusión'
    
    # Crear gráfica
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Etiqueta Verdadera')
    plt.xlabel('Etiqueta Predicha')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename = 'confusion_matrix_normalized.png' if normalize else 'confusion_matrix.png'
        plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight')
    
    plt.show()

def plot_class_distribution(labels, class_names, output_dir=None):
    """
    Grafica la distribución de clases en el dataset
    
    Args:
        labels: Array de etiquetas
        class_names: Lista de nombres de clases
        output_dir: Directorio donde guardar la gráfica (opcional)
    """
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(unique)), counts, tick_label=[class_names[i] for i in unique])
    plt.title('Distribución de Clases en el Dataset')
    plt.xlabel('Clases')
    plt.ylabel('Número de Muestras')
    plt.xticks(rotation=45, ha='right')
    
    # Añadir valores en las barras
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'class_distribution.png'))
    
    plt.show()

def plot_sample_frames(video_paths, labels, class_names, num_samples=5, output_dir=None):
    """
    Muestra frames de muestra de cada clase
    
    Args:
        video_paths: Lista de rutas de video
        labels: Lista de etiquetas correspondientes
        class_names: Lista de nombres de clases
        num_samples: Número de muestras por clase a mostrar
        output_dir: Directorio donde guardar las gráficas (opcional)
    """
    from src.data_utils import extract_frames
    
    # Obtener índices de muestras para cada clase
    class_indices = {}
    for i, label in enumerate(labels):
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(i)
    
    # Crear una figura para cada clase
    for class_id, indices in class_indices.items():
        if len(indices) == 0:
            continue
            
        # Seleccionar muestras aleatorias
        sample_indices = np.random.choice(indices, min(num_samples, len(indices)), replace=False)
        
        # Crear figura
        fig, axes = plt.subplots(1, len(sample_indices), figsize=(15, 3))
        if len(sample_indices) == 1:
            axes = [axes]
        
        fig.suptitle(f'Clase: {class_names[class_id]}', fontsize=16)
        
        for i, idx in enumerate(sample_indices):
            # Extraer el primer frame de cada video
            frames = extract_frames(video_paths[idx], sequence_length=1, 
                                  image_height=224, image_width=224)
            
            if frames is not None:
                # Convertir de preprocess_input a formato de visualización
                frame = frames[0]
                frame = (frame - frame.min()) / (frame.max() - frame.min())
                
                axes[i].imshow(frame)
                axes[i].set_title(f'Muestra {i+1}')
                axes[i].axis('off')
        
        plt.tight_layout()
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            class_name_clean = class_names[class_id].replace(" ", "_").lower()
            plt.savefig(os.path.join(output_dir, f'sample_frames_{class_name_clean}.png'))
        
        plt.show()

def plot_metrics_comparison(metrics_dict, metric_name, output_dir=None):
    """
    Compara métricas entre diferentes experimentos o configuraciones
    
    Args:
        metrics_dict: Diccionario con {nombre_del_experimento: valor_métrica}
        metric_name: Nombre de la métrica a comparar
        output_dir: Directorio donde guardar la gráfica (opcional)
    """
    names = list(metrics_dict.keys())
    values = list(metrics_dict.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(names)), values)
    plt.title(f'Comparación de {metric_name}')
    plt.xlabel('Experimentos/Configuraciones')
    plt.ylabel(metric_name)
    plt.xticks(range(len(names)), names, rotation=45, ha='right')
    
    # Añadir valores en las barras
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f'{metric_name}_comparison.png'))
    
    plt.show()


