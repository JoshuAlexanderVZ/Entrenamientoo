#Antes de iniciar modifica el archivo data.yaml y descarga lo de requiremets.txt
from ultralytics import YOLO

# Cargar el modelo base (puede ser yolov8n.pt, yolov8s.pt, etc.)
model = YOLO("yolov8n.pt")

# Entrenamiento
train_results = model.train(


    data="/home/joshua/Descargas/corn pest 2.v1-cornpest_new.yolov8/data.yaml",  # Ruta del dataset
    epochs=500,          # Número de épocas
    batch=16,            # Tamaño del batch
    imgsz=640,           # Tamaño de imagen
    lr0=0.001,           # Learning rate inicial
    device=0,            # GPU (usa 0 si tienes una sola GPU Nvidia; usa "cpu" si no)
    patience=50,         # Para detener temprano si no mejora (opcional)
    augment=True,        # Activar aumentos de datos
    verbose=True         # Muestra más información en consola (opcional)
)
