import cv2
import os
import numpy as np
from PIL import Image

reconocedor = cv2.face.LBPHFaceRecognizer_create()
# CORRECCIÓN 1: Usar la ruta interna de OpenCV para asegurar que encuentre el XML
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_images_and_labels(path):
    # Verificamos si la carpeta existe
    if not os.path.exists(path):
        print(f"Error: La carpeta '{path}' no existe.")
        return [], []

    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    rostros = []
    ids = []

    for path_imagen in image_paths:
        img_pil = Image.open(path_imagen).convert('L')
        img_numpy = np.array(img_pil, 'uint8')
        
        try:
            # Extraer ID: user.1.25.jpg -> el [1] es el ID
            id_user = int(os.path.split(path_imagen)[-1].split(".")[1])
            rostros.append(img_numpy)
            ids.append(id_user)
        except Exception as e:
            print(f"Saltando archivo {path_imagen} por error de nombre.")

    return rostros, ids

print("Entrenando....espere")
caras, lista_ids = get_images_and_labels('data')

# CORRECCIÓN 2: Verificar que haya datos antes de entrenar
if len(caras) > 0:
    reconocedor.train(caras, np.array(lista_ids))
    # Basta con usar .write() o .save(), no necesitas ambos (write es más común en versiones nuevas)
    reconocedor.write('trainer.yml')
    print(f"Éxito: Modelo trainer.yml creado con {len(caras)} fotos.")
else:
    print("Error: No se encontraron fotos válidas en la carpeta 'data'. Revisa que tus fotos terminen en .jpg")