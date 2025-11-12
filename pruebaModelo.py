from ultralytics import YOLO

# Cargar modelo entrenado
model = YOLO("..../runs/detect/train/weights/best.pt")

# Probar con una imagen, video o cámara (0 para webcam)
results = model.predict(
    source="/home/joshua/Descargas/prueba.jpg",  #ruta de imamgen/video o 0 para cámara
    conf=0.25,
    show=True,
    save=True
)

print("✅ Detección completada. Resultados guardados en 'runs/predict'")
