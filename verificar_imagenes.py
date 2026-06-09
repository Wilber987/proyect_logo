from PIL import Image
import os

carpetas = [
    "dataset/upds",
    "dataset/no_upds"
]

for carpeta in carpetas:

    print(f"\nRevisando {carpeta}")

    for archivo in os.listdir(carpeta):

        ruta = os.path.join(carpeta, archivo)

        try:

            img = Image.open(ruta)
            img.verify()

            print("OK:", archivo)

        except Exception as e:

            print("ERROR:", archivo)
            print(e)