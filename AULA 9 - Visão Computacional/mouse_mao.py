import math
import os
import time
import urllib.request

# Limita threads de bibliotecas numéricas para execução contida em 1 CPU
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

LARGURA_TELA, ALTURA_TELA = pyautogui.size()

MODELO_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODELO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Ligações clássicas dos 21 pontos da mão
CONEXOES_MAO = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Polegar
    (0, 5), (5, 6), (6, 7), (7, 8),       # Indicador
    (5, 9), (9, 10), (10, 11), (11, 12),  # Médio
    (9, 13), (13, 14), (14, 15), (15, 16),# Anelar
    (13, 17), (17, 18), (18, 19), (19, 20), # Mindinho
    (0, 17)
]

MARGEM_CAMERA = 100
SUAVIZACAO = 5
DISTANCIA_CLIQUE = 35
COOLDOWN_CLIQUE = 0.6


def garantir_modelo(caminho: str) -> str:
    if not os.path.exists(caminho):
        print("A descarregar modelo hand_landmarker.task...")
        urllib.request.urlretrieve(MODELO_URL, caminho)
    return caminho


def desenhar_mao(frame, landmarks, larg: int, alt: int) -> None:
    pontos = [(int(lm.x * larg), int(lm.y * alt)) for lm in landmarks]
    for a, b in CONEXOES_MAO:
        cv2.line(frame, pontos[a], pontos[b], (180, 180, 180), 2)
    for px, py in pontos:
        cv2.circle(frame, (px, py), 4, (0, 212, 255), -1)


def executar_controle_mao(indice_camera: int = 0) -> None:
    caminho_modelo = garantir_modelo(MODELO_PATH)

    cap = cv2.VideoCapture(indice_camera)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmara {indice_camera}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    opcoes = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=caminho_modelo),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    pos_x_ant, pos_y_ant = 0.0, 0.0
    ultimo_clique = 0.0
    tempo_inicial = time.perf_counter()

    print("Controlo por mão iniciado. Pressione 'q' ou ESC para sair.")

    with mp_vision.HandLandmarker.create_from_options(opcoes) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                frame = cv2.flip(frame, 1)
                alt, larg, _ = frame.shape

                cv2.rectangle(
                    frame,
                    (MARGEM_CAMERA, MARGEM_CAMERA),
                    (larg - MARGEM_CAMERA, alt - MARGEM_CAMERA),
                    (0, 212, 255),
                    2,
                )

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.perf_counter() - tempo_inicial) * 1000)

                resultado = landmarker.detect_for_video(mp_imagem, timestamp_ms)

                if resultado.hand_landmarks:
                    mao = resultado.hand_landmarks[0]
                    desenhar_mao(frame, mao, larg, alt)

                    # Landmark 8: ponta do indicador | Landmark 4: ponta do polegar
                    indicador = mao[8]
                    polegar = mao[4]

                    ix = int(indicador.x * larg)
                    iy = int(indicador.y * alt)
                    px = int(polegar.x * larg)
                    py = int(polegar.y * alt)

                    cv2.circle(frame, (ix, iy), 9, (0, 255, 136), -1)
                    cv2.circle(frame, (px, py), 9, (255, 180, 0), -1)
                    cv2.line(frame, (ix, iy), (px, py), (255, 255, 255), 2)

                    ix_c = max(MARGEM_CAMERA, min(larg - MARGEM_CAMERA, ix))
                    iy_c = max(MARGEM_CAMERA, min(alt - MARGEM_CAMERA, iy))

                    norm_x = (ix_c - MARGEM_CAMERA) / (larg - 2 * MARGEM_CAMERA)
                    norm_y = (iy_c - MARGEM_CAMERA) / (alt - 2 * MARGEM_CAMERA)

                    alvo_x = norm_x * LARGURA_TELA
                    alvo_y = norm_y * ALTURA_TELA

                    atual_x = pos_x_ant + (alvo_x - pos_x_ant) / SUAVIZACAO
                    atual_y = pos_y_ant + (alvo_y - pos_y_ant) / SUAVIZACAO

                    pyautogui.moveTo(int(atual_x), int(atual_y))
                    pos_x_ant, pos_y_ant = atual_x, atual_y

                    dist = math.hypot(ix - px, iy - py)
                    agora = time.time()

                    cv2.putText(
                        frame,
                        f"X:{int(atual_x)} Y:{int(atual_y)} | Pinca:{int(dist)}px",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 136),
                        2,
                    )

                    if dist < DISTANCIA_CLIQUE and (agora - ultimo_clique) > COOLDOWN_CLIQUE:
                        pyautogui.click()
                        ultimo_clique = agora

                cv2.imshow("Mao -> Rato (1 CPU)", frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    executar_controle_mao(indice_camera=0)