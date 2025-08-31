from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, TimeDistributed, LSTM, GRU,
                                   Dense, Dropout, GlobalAveragePooling2D, Flatten,
                                   BatchNormalization)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

def create_action_recognition_model(sequence_length, image_height, image_width, num_classes, 
                                   lstm_units=128, dropout_rate=0.5, trainable_cnn=False,
                                   regularization_rate=0.001, use_batchnorm=True,
                                   intermediate_dense_units=64, rnn_type='lstm'):
    """
    Crea modelo híbrido CNN-RNN con ResNet50 preentrenada
    
    Args:
        sequence_length: Número de frames en la secuencia
        image_height: Alto de las imágenes
        image_width: Ancho de las imágenes
        num_classes: Número de clases de salida
        lstm_units: Número de unidades en la capa LSTM/GRU
        dropout_rate: Tasa de dropout para regularización
        trainable_cnn: Si las capas de la CNN se deben entrenar o no
        regularization_rate: Tasa de regularización L2
        use_batchnorm: Si se usa Batch Normalization
        intermediate_dense_units: Unidades en la capa densa intermedia
        rnn_type: Tipo de RNN ('lstm' o 'gru')
    
    Returns:
        Modelo compilado de Keras
    """
    # Capa de entrada
    input_layer = Input(shape=(sequence_length, image_height, image_width, 3))
    
    # CNN base (ResNet50 preentrenada)
    cnn_base = ResNet50(weights='imagenet', include_top=False, 
                       input_shape=(image_height, image_width, 3))
    
    # Congelar capas CNN si no se van a fine-tunear
    if not trainable_cnn:
        for layer in cnn_base.layers:
            layer.trainable = False
    
    # Capa TimeDistributed para aplicar CNN a cada frame
    cnn_output = TimeDistributed(cnn_base)(input_layer)
    
    # Extracción de características
    cnn_features = TimeDistributed(GlobalAveragePooling2D())(cnn_output)
    
    # Capa RNN para modelado temporal
    if rnn_type.lower() == 'gru':
        rnn_out = GRU(lstm_units, return_sequences=False, 
                     kernel_regularizer=l2(regularization_rate))(cnn_features)
    else:
        rnn_out = LSTM(lstm_units, return_sequences=False, 
                      kernel_regularizer=l2(regularization_rate))(cnn_features)
    
    # Batch Normalization
    if use_batchnorm:
        rnn_out = BatchNormalization()(rnn_out)
    
    # Regularización
    if dropout_rate > 0:
        rnn_out = Dropout(dropout_rate)(rnn_out)
    
    # Capa densa intermedia con regularización
    dense_layer = Dense(intermediate_dense_units, activation='relu', 
                       kernel_regularizer=l2(regularization_rate))(rnn_out)
    
    # Más regularización
    if dropout_rate > 0:
        dense_layer = Dropout(dropout_rate/2)(dense_layer)
    
    # Capa de salida
    output_layer = Dense(num_classes, activation='softmax')(dense_layer)
    
    # Crear modelo
    model = Model(inputs=input_layer, outputs=output_layer)
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def unfreeze_cnn_layers(model, unfreeze_last_n_layers=10, learning_rate=0.00001):
    """
    Descongela las últimas n capas de la CNN para fine-tuning
    
    Args:
        model: Modelo de Keras
        unfreeze_last_n_layers: Número de capas a descongelar desde el final
        learning_rate: Tasa de aprendizaje para fine-tuning
    
    Returns:
        Modelo con capas descongeladas
    """
    # Encontrar la capa TimeDistributed que contiene la CNN
    for layer in model.layers:
        if isinstance(layer, TimeDistributed):
            cnn_model = layer.layer
            break
    else:
        print("No se encontró capa TimeDistributed con CNN")
        return model
    
    # Descongelar últimas n capas
    total_layers = len(cnn_model.layers)
    for i, layer in enumerate(cnn_model.layers):
        layer.trainable = (i >= total_layers - unfreeze_last_n_layers)
    
    # Recompilar modelo con nuevo learning rate más bajo
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_simple_model(sequence_length, image_height, image_width, num_classes):
    """
    Crea un modelo más simple para pruebas rápidas
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, TimeDistributed
    
    model = Sequential([
        # Capa TimeDistributed para aplicar las mismas convoluciones a cada frame
        TimeDistributed(Conv2D(16, (3, 3), activation='relu'), 
                       input_shape=(sequence_length, image_height, image_width, 3)),
        TimeDistributed(MaxPooling2D(2, 2)),
        TimeDistributed(Conv2D(32, (3, 3), activation='relu')),
        TimeDistributed(MaxPooling2D(2, 2)),
        TimeDistributed(Conv2D(64, (3, 3), activation='relu')),
        TimeDistributed(MaxPooling2D(2, 2)),
        
        # Aplanar para LSTM
        TimeDistributed(Flatten()),
        
        # LSTM para secuencias temporales
        LSTM(64),
        
        # Capas fully connected
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model



def create_hybrid_model(sequence_length, image_height, image_width, num_classes, 
                       lstm_units=128, dropout_rate=0.5, trainable_cnn=False):
    """
    Crea modelo híbrido CNN-RNN con ResNet50 preentrenada
    """
    # Capa de entrada
    input_layer = Input(shape=(sequence_length, image_height, image_width, 3))
    
    # CNN base (ResNet50 preentrenada)
    cnn_base = ResNet50(weights='imagenet', include_top=False, 
                       input_shape=(image_height, image_width, 3))
    
    # Congelar capas CNN si no se van a fine-tunear
    if not trainable_cnn:
        for layer in cnn_base.layers:
            layer.trainable = False
    
    # Capa TimeDistributed para aplicar CNN a cada frame
    cnn_output = TimeDistributed(cnn_base)(input_layer)
    
    # Extracción de características (2 opciones)
    # Opción 1: Global Average Pooling (mejor para preservar información espacial)
    cnn_features = TimeDistributed(GlobalAveragePooling2D())(cnn_output)
    
    # Opción 2: Flatten (alternativa)
    # cnn_features = TimeDistributed(Flatten())(cnn_output)
    
    # Capa LSTM para modelado temporal
    lstm_out = LSTM(lstm_units, return_sequences=False)(cnn_features)
    
    # Regularización
    if dropout_rate > 0:
        lstm_out = Dropout(dropout_rate)(lstm_out)
    
    # Capa de salida
    output_layer = Dense(num_classes, activation='softmax')(lstm_out)
    
    # Crear modelo
    model = Model(inputs=input_layer, outputs=output_layer)
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

