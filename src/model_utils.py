
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, TimeDistributed, LSTM, GRU,
                                   Dense, Dropout, GlobalAveragePooling2D, Flatten,
                                   BatchNormalization, Bidirectional, GlobalAveragePooling1D)
from tensorflow.keras.applications import ResNet50, EfficientNetB4
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras import backend as K
from tensorflow.keras.applications import ResNet50


def create_advanced_action_recognition_model(sequence_length, image_height, image_width, num_classes, 
                                           lstm_units=256, dropout_rate=0.5, trainable_cnn=False,
                                           regularization_rate=0.001, use_batchnorm=True,
                                           intermediate_dense_units=128, rnn_type='lstm',
                                           use_attention=True, use_bidirectional=True):
    """
    Crea modelo híbrido CNN-RNN avanzado con EfficientNetB4 preentrenada
    """
    # Capa de entrada - Asegurar que es para 3 canales (RGB)
    input_layer = Input(shape=(sequence_length, image_height, image_width, 3))
    
    # CNN base (EfficientNetB4 preentrenada) - Especificar 3 canales
    cnn_base = ResNet50(weights='imagenet', include_top=False, 
                   input_shape=(image_height, image_width, 3))
    
    # Congelar capas CNN si no se van a fine-tunear
    if not trainable_cnn:
        for layer in cnn_base.layers:
            layer.trainable = False
    
    # El resto del código permanece igual...
    # Capa TimeDistributed para aplicar CNN a cada frame
    cnn_output = TimeDistributed(cnn_base)(input_layer)
    
    # Extracción de características con Global Average Pooling
    cnn_features = TimeDistributed(GlobalAveragePooling2D())(cnn_output)
    
    # Mecanismo de atención
    if use_attention:
        # Atención simple para secuencias
        attention = Dense(1, activation='tanh')(cnn_features)
        attention = tf.keras.layers.Flatten()(attention)
        attention = tf.keras.layers.Activation('softmax')(attention)
        attention = tf.keras.layers.RepeatVector(cnn_features.shape[-1])(attention)
        attention = tf.keras.layers.Permute([2, 1])(attention)
        
        # Aplicar atención
        attended_features = tf.keras.layers.Multiply()([cnn_features, attention])
        cnn_features = attended_features
    
    # Capa RNN para modelado temporal
    if rnn_type.lower() == 'gru':
        rnn_layer = GRU(lstm_units, return_sequences=True, 
                       kernel_regularizer=l2(regularization_rate))
    else:
        rnn_layer = LSTM(lstm_units, return_sequences=True, 
                        kernel_regularizer=l2(regularization_rate))
    
    # Hacer la RNN bidireccional si se solicita
    if use_bidirectional:
        rnn_out = Bidirectional(rnn_layer)(cnn_features)
    else:
        rnn_out = rnn_layer(cnn_features)
    
    # Batch Normalization
    if use_batchnorm:
        rnn_out = BatchNormalization()(rnn_out)
    
    # Pooling temporal
    temporal_pooling = GlobalAveragePooling1D()(rnn_out)
    
    # Regularización
    if dropout_rate > 0:
        temporal_pooling = Dropout(dropout_rate)(temporal_pooling)
    
    # Capas densas intermedias con regularización
    dense_layer = Dense(intermediate_dense_units, activation='relu', 
                       kernel_regularizer=l2(regularization_rate))(temporal_pooling)
    dense_layer = BatchNormalization()(dense_layer)
    dense_layer = Dropout(dropout_rate/2)(dense_layer)
    
    dense_layer2 = Dense(intermediate_dense_units//2, activation='relu', 
                        kernel_regularizer=l2(regularization_rate/2))(dense_layer)
    dense_layer2 = BatchNormalization()(dense_layer2)
    dense_layer2 = Dropout(dropout_rate/3)(dense_layer2)
    
    # Capa de salida
    output_layer = Dense(num_classes, activation='softmax')(dense_layer2)
    
    # Crear modelo
    model = Model(inputs=input_layer, outputs=output_layer)
    
    # Compilar modelo
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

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

