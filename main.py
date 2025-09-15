import cv2
from ultralytics import YOLO
from datetime import datetime
import time
import os

# Cargar modelo YOLO
model = YOLO("yolov8n.pt")

# Abrir cámara
cap = cv2.VideoCapture(0)

# Archivo de log
log_file = open("detecciones.txt", "a")

# Variables para detección prolongada
persona_detectada_inicio = None
foto_tomada = False

# Crear carpeta para guardar imágenes si no existe
if not os.path.exists("capturas"):
    os.makedirs("capturas")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detecciones = results[0].boxes

    # Filtrar solo personas
    personas = [d for d in detecciones if int(d.cls) == 0]

    ahora = datetime.now()
    mensaje = ""

    if len(personas) > 0:
        if persona_detectada_inicio is None:
            persona_detectada_inicio = time.time()
            foto_tomada = False  # reinicia el estado

        duracion = time.time() - persona_detectada_inicio

        mensaje = f"[{ahora.strftime('%Y-%m-%d %H:%M:%S')}] Personas detectadas: {len(personas)} (duración: {duracion:.1f}s)"
        print(mensaje)
        log_file.write(mensaje + "\n")
        log_file.flush()

        # Si ya pasó 5s y no hemos tomado foto, tomarla
        if duracion >= 5 and not foto_tomada:
            nombre_archivo = f"capturas/deteccion_{ahora.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
            cv2.imwrite(nombre_archivo, frame)
            print(f"📸 Foto tomada: {nombre_archivo}")
            log_file.write(f"[{ahora.strftime('%Y-%m-%d %H:%M:%S')}] 📸 Foto tomada: {nombre_archivo}\n")
            log_file.flush()
            foto_tomada = True

    else:
        # Reiniciar si no hay personas
        persona_detectada_inicio = None
        foto_tomada = False
        mensaje = f"[{ahora.strftime('%Y-%m-%d %H:%M:%S')}] Sin personas detectadas"
        print(mensaje)
        log_file.write(mensaje + "\n")
        log_file.flush()

    # Mostrar video con anotaciones
    annotated_frame = results[0].plot()
    cv2.imshow("Detección de personas", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
log_file.close()
cv2.destroyAllWindows()
