import cv2
import os

if not os.path.exists('data'):
    os.makedirs('data')


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

user_id = input("Ingrese ID numerico: ")
count = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = face_cascade.detectMultiScale(gris, 1.3, 5)

    for (x, y, w, h) in rostros:
        count += 1 
        
        
        recorte_rostro = gris[y:y+h, x:x+w]
        
        cv2.imwrite(f"data/user.{user_id}.{count}.jpg", recorte_rostro)
        
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow('capturando rostro', frame)
    
   
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Captura finalizada. Se guardaron {count} imágenes en la carpeta 'data'.")