import cv2
import sqlite3
import time
from datetime import datetime

class SmartGate:
    def __init__(self):
        self.cap = cv2.VideoCapture(0) # Inicia la camara 
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Cargar la IA entrenada
        self.reconocedor = cv2.face.LBPHFaceRecognizer_create()
        self.reconocedor.read('trainer.yml')

        # Configuracion de la base de datos
        self.conn = sqlite3.connect('smart_gate.db')
        self.cursor = self.conn.cursor()
        
       
        self.cursor.execute(''' CREATE TABLE IF NOT EXISTS registros
                            (id INTEGER PRIMARY KEY AUTOINCREMENT, nombre TEXT, estado TEXT, fecha TEXT)''')
        self.conn.commit()

        # Diccionario de usuarios 
        self.usuarios = {1: "michael", 2: "prueba"}

        
        self.ultimo_registro = 0
        self.cooldown = 10

    def registrar_acceso(self, nombre, estado):
        ahora = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
      
        self.cursor.execute("INSERT INTO registros (nombre, estado, fecha) VALUES (?, ?, ?)", (nombre, estado, ahora))
        self.conn.commit() # Corregido comit -> commit
        print(f"Acceso {estado} para {nombre} registrado a las {ahora}")

    def iniciar(self):
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            
            frame = cv2.flip(frame, 1)
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            rostros = self.face_cascade.detectMultiScale(gris, 1.3, 5)

            for (x, y, w, h) in rostros:
                roi_gris = gris[y:y+h, x:x+w]

               
                id_user, error = self.reconocedor.predict(roi_gris)
                
                # Logica de decision (Umbral de confianza)
                if error < 70:
                    nombre = self.usuarios.get(id_user, "Desconocido")
                    color = (0, 255, 0) # Verde
                    estado = "Autorizado"
                else: 
                    nombre = "Desconocido"
                    color = (0, 0, 255) # Rojo
                    estado = "Intruso"

                # Logica del cooldown
               
                if (time.time() - self.ultimo_registro) > self.cooldown:
                    self.registrar_acceso(nombre, estado)
                    self.ultimo_registro = time.time()

                # Dibujar visualmente en el frame
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{nombre} ({int(error)})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow('smart-gate: Control de acceso', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        self.conn.close()

if __name__ == "__main__":
    gate = SmartGate()
    gate.iniciar() 


