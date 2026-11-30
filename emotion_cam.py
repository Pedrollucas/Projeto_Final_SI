import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Carregar o modelo treinado
model = load_model('emotion_cnn.keras', compile=False)

# Classes de emoções
emocoes = [
    'Raiva',
    'Nojo',
    'Medo',
    'Felicidade',
    'Neutro',
    'Tristeza',
    'Surpresa'
]

# Detector de rostos do OpenCV
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Iniciar a câmera
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    print("Erro: não foi possível abrir a câmera.")
    exit()
    
while True:

    ret, frame = camera.read()

    if not ret:
        break

    # Converter imagem para escala de cinza
    image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar rostos
    faces = face_detector.detectMultiScale(
        image_gray,
        scaleFactor=1.3, 
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        # Recortar o rosto
        face = image_gray[y:y+h, x:x+w]

        # Redimensionar para 75x75
        face = cv2.resize(face, (75, 75))

        # Normalizar os pixels
        face = face.astype('float32') / 255.0

        # Preparar a imagem para o modelo
        face = np.expand_dims(face, axis=0)  # Adiciona dimensões para batch 
        face = np.expand_dims(face, axis=-1) # Adiciona dimensão de canal 

        # Prever a emoção
        previsao = model.predict(face, verbose=0)

        indice = np.argmax(previsao)
        emocao = emocoes[indice]
        confianca = np.max(previsao) * 100

        # Desenhar retângulo no rosto
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),  # w e h são a largura e altura do rosto
            (0, 255, 0),
            2
        )

        # Exibir emoção e confiança
        texto = f'{emocao}: {confianca:.1f}%'

        cv2.putText(
            frame,
            texto,
            (x, y-10), # Posição do texto acima do rosto
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, # Tamanho da fonte
            (0, 255, 255),
            2 
        )

    # Mostrar imagem
    cv2.imshow('Detector de Emocoes', frame)
    

    # Encerrar ao pressionar Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
