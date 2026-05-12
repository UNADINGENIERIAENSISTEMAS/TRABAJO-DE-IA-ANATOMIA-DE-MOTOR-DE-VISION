import cv2
import sqlite3
from datetime import datetime

class visionEngine:
    """Algoritmos de procesamiento de imagen"""

    def __init__(self):
        # 0 camara por defecto. 1 o 2 para externas
        self.cap = cv2.VideoCapture(0)

        # 1 CARGAR EL CLASIFICADOR (EL CEREBRO)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # 2 CONECTAR BASE DE DATOS (LA MEMORIA)
        self.conn = sqlite3.connect('vision_guard.db')
        self.cursor = self.conn.cursor()
        
        self.cursor.execute(''' CREATE TABLE IF NOT EXISTS registros
                            (id INTEGER PRIMARY KEY AUTOINCREMENT, fecha TEXT, evento TEXT)''')
        self.conn.commit()

        if not self.cap.isOpened():
            print("Error:No se pudo acceder a la camara")
            exit()

    def registrar_evento(self):
        """Guarda la deteccion en la base de datos"""
        ahora = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        # CORRECCIÓN 2: Los paréntesis de la ejecución de SQL estaban mal cerrados
        self.cursor.execute("INSERT INTO registros (fecha, evento) VALUES (?, ?)", (ahora, "Rostro Detectado"))
        self.conn.commit()
        print(f"log generado: {ahora}") 

    def iniciar_transmision(self):
        print("iniciando vision artificial--- presiona la tecla 'q' para salir ")

        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break

            frame_espejo = cv2.flip(frame, 1)
            gris = cv2.cvtColor(frame_espejo, cv2.COLOR_BGR2GRAY)
            Desenfocado = cv2.GaussianBlur(gris, (7,7), 0)

            # Deteccion de rostros 
            rostros = self.face_cascade.detectMultiScale(Desenfocado, 1.3, 5)

            # Dibujar recuadro y registrar 
            for (x, y, w, h) in rostros:
                # CORRECCIÓN 3: Faltaba el color en el rectángulo (ej. Verde: (0, 255, 0))
                cv2.rectangle(frame_espejo, (x, y), (x+w, y+h), (0, 255, 0), 2)
                self.registrar_evento() 

            cv2.imshow("Vision-guard: Original (RGB)", frame_espejo)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        self.liberar_recursos()

    def liberar_recursos(self):
        """Cerrar procesos y limpiar memoria"""
        self.cap.release()
        self.conn.close() 
        cv2.destroyAllWindows()
        print("Recursos liberados. apagando sistema")

# Ejecucion principal 
if __name__ == "__main__":
    motor = visionEngine()
    motor.iniciar_transmision()