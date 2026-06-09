import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint


RUTA_DATASET = "dataset"

ANCHO = 224
ALTO = 224
BATCH_SIZE = 4
EPOCHS = 20
MODELO_GUARDADO = "modelo_upds.h5"
UMBRAL = 0.70


def entrenar():
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.20,
        rotation_range=30,
        zoom_range=0.30,
        brightness_range=(0.7, 1.3),
        horizontal_flip=True
    )

    train_generator = datagen.flow_from_directory(
        RUTA_DATASET,
        target_size=(ALTO, ANCHO),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True
    )

    valid_generator = datagen.flow_from_directory(
        RUTA_DATASET,
        target_size=(ALTO, ANCHO),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False
    )

    print("\nCLASES ENCONTRADAS:")
    print(train_generator.class_indices)
    
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.40)(x)
    x = Dense(
        128,
        activation="relu"
    )(x)

    salida = Dense(
        1,
        activation="sigmoid"
    )(x)

    modelo = Model(
        inputs=base_model.input,
        outputs=salida
    )

    modelo.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    checkpoint = ModelCheckpoint(
        MODELO_GUARDADO,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    modelo.fit(
        train_generator,
        validation_data=valid_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint]
    )

    print("\nMODELO ENTRENADO CORRECTAMENTE")
    print("Modelo guardado en:", MODELO_GUARDADO)

def predecir(ruta_imagen):
    try:
        modelo = tf.keras.models.load_model(
            MODELO_GUARDADO
        )

    except:
        print("\nNo existe el modelo entrenado.")
        print("Primero seleccione la opción 1.")
        return

    imagen = cv2.imread(ruta_imagen)

    if imagen is None:
        print("\nNo se pudo abrir la imagen.")
        return

    imagen = cv2.resize(
        imagen,
        (224, 224)
    )

    imagen = imagen.astype("float32") / 255.0
    imagen = np.expand_dims(
        imagen,
        axis=0
    )

    prediccion = modelo.predict(
        imagen,
        verbose=0
    )[0][0]

    print("\n==============================")
    print("RESULTADO")
    print("==============================")

    print(
        f"Valor predecido del modelo: {prediccion:.4f}"
    )

    if prediccion >= UMBRAL:
        confianza = prediccion * 100
        print(
            f"Confianza UPDS: {confianza:.2f}%"
        )

        print(
            "ES LA INSTITUCIÓN UPDS"
        )

    else:

        confianza = (1 - prediccion) * 100
        print(
            f"Confianza NO UPDS: {confianza:.2f}%"
        )

        print(
            "NO ES EL LOGO DE LA UPDS"
        )
    print("==============================\n")
    

if __name__ == "__main__":

    print("\n==============================")
    print("DETECTOR DE LOGO UPDS")
    print("==============================")
    print("1. Entrenar")
    print("2. Detectar")

    opcion = input("\nSeleccione: ")
    if opcion == "1":
        entrenar()

    elif opcion == "2":
        ruta = input(
            "\nRuta de la imagen: "
        )
        predecir(ruta)

    else:
        print("\nOpción incorrecta")