import os
import time
from collections import deque

# Limita paralelismo para manter execução contida em 1 CPU
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(1)


def carregar_cascade_face() -> cv2.CascadeClassifier:
    caminho_xml = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(caminho_xml)
    if cascade.empty():
        raise RuntimeError("Não foi possível carregar o Haar Cascade de face do OpenCV.")
    return cascade


def rosto_bem_enquadrado(
    x1: int, y1: int, x2: int, y2: int, larg_f: int, alt_f: int
) -> bool:
    """Evita classificar recortes minúsculos ou cortados demais nas bordas."""
    larg_r = x2 - x1
    alt_r = y2 - y1
    if larg_r < 65 or alt_r < 65:
        return False
    # Se encosta muito na borda superior e tem pouca altura, provavelmente é só testa/topo
    if y1 <= 3 and alt_r < 95:
        return False
    if x1 < 0 or y1 < 0 or x2 > larg_f or y2 > alt_f:
        return False
    return True


def classificar_emocao_leve(rosto_bgr: np.ndarray) -> tuple[str, float, dict]:
    """
    Estima expressão facial de forma leve em 1 CPU usando bordas (Canny)
    e brilho médio nas regiões de olhos/sobrancelhas e boca.
    """
    if rosto_bgr is None or rosto_bgr.size == 0:
        return "Neutro", 0.50, {"olhos": 0.0, "boca": 0.0, "brilho": 0.0}

    gray = cv2.cvtColor(rosto_bgr, cv2.COLOR_BGR2GRAY)
    gray_norm = cv2.resize(gray, (96, 96))
    # CLAHE evita estourar tanto o ruído quanto equalizeHist simples
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray_proc = clahe.apply(gray_norm)
    gray_blur = cv2.GaussianBlur(gray_proc, (3, 3), 0)

    alt, larg = gray_blur.shape
    regiao_olhos = gray_blur[
        int(alt * 0.22) : int(alt * 0.46),
        int(larg * 0.16) : int(larg * 0.84),
    ]
    regiao_boca = gray_blur[
        int(alt * 0.60) : int(alt * 0.88),
        int(larg * 0.24) : int(larg * 0.76),
    ]

    bordas_olhos = cv2.Canny(regiao_olhos, 70, 160)
    bordas_boca = cv2.Canny(regiao_boca, 70, 160)

    d_olhos = float(np.mean(bordas_olhos > 0))
    d_boca = float(np.mean(bordas_boca > 0))
    brilho = float(np.mean(regiao_boca)) / 255.0

    scores = {
        "Surpreso": 0.0,
        "Feliz": 0.0,
        "Bravo": 0.0,
        "Triste": 0.0,
        "Neutro": 0.42,
    }

    # Surpreso: exige sinal bem forte tanto na área superior quanto na boca
    if d_olhos >= 0.18 and d_boca >= 0.15:
        scores["Surpreso"] += (d_olhos * 2.0) + (d_boca * 2.0)

    # Feliz: sorriso/abertura na boca com brilho maior (dentes/lábios) sem exagero de surpresa
    if d_boca >= 0.11 and brilho >= 0.42 and not (d_olhos >= 0.18 and d_boca >= 0.15):
        scores["Feliz"] += (d_boca * 2.5) + max(0.0, brilho - 0.40)

    # Bravo: sobrancelhas/olhos tensos com borda moderada e boca sem abertura exagerada
    if 0.06 <= d_olhos <= 0.175 and d_boca >= 0.07:
        scores["Bravo"] += 0.35 + (d_olhos * 1.4) + (d_boca * 1.6)

    # Triste: pouca atividade na boca e brilho mais contido
    if d_boca <= 0.08 and brilho <= 0.44:
        scores["Triste"] += 0.30 + ((0.09 - d_boca) * 2.2) + max(0.0, 0.45 - brilho)

    emocao_escolhida = max(scores, key=scores.get)
    melhor_score = scores[emocao_escolhida]
    confianca = max(0.45, min(0.92, 0.42 + melhor_score * 0.32))

    metricas = {
        "olhos": round(d_olhos, 3),
        "boca": round(d_boca, 3),
        "brilho": round(brilho, 3),
    }
    return emocao_escolhida, confianca, metricas


def desenhar_deteccao_rosto(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    emocao: str,
    score: float,
    metricas: dict,
) -> None:
    alt_f, _, _ = frame.shape
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 212, 255), 2)
    cv2.putText(
        frame,
        f"{emocao} ({score:.2f})",
        (x1, max(y1 - 8, 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 136),
        2,
    )
    cv2.putText(
        frame,
        f"O:{metricas['olhos']:.2f} B:{metricas['boca']:.2f} Br:{metricas['brilho']:.2f}",
        (x1, min(y2 + 18, alt_f - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 220, 0),
        1,
    )


def detectar_emocoes_camera(
    indice_camera: int = 0,
    modelo_yolo: str = "yolov8n.pt",
    tamanho_img: int = 416,
    conf_yolo: float = 0.40,
) -> None:
    cap = cv2.VideoCapture(indice_camera)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmera {indice_camera}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    yolo = YOLO(modelo_yolo)
    face_cascade = carregar_cascade_face()
    tempo_anterior = time.perf_counter()
    historico_emocoes = deque(maxlen=5)

    print(
        "Detector de emoções (YOLO + OpenCV em 1 CPU) iniciado. "
        "Pressione 'q' ou ESC para sair."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            alt_f, larg_f, _ = frame.shape

            resultados = yolo.predict(
                source=frame,
                classes=[0],
                imgsz=tamanho_img,
                conf=conf_yolo,
                device="cpu",
                verbose=False,
            )

            rostos_analisados = 0

            for res in resultados:
                for caixa in res.boxes:
                    px1, py1, px2, py2 = map(int, caixa.xyxy[0].tolist())
                    px1 = max(0, px1)
                    py1 = max(0, py1)
                    px2 = min(larg_f, px2)
                    py2 = min(alt_f, py2)

                    altura_pessoa = max(1, py2 - py1)
                    cabeca_y2 = min(py2, py1 + int(altura_pessoa * 0.50))
                    recorte_cabeca = frame[py1:cabeca_y2, px1:px2]

                    if recorte_cabeca.size == 0:
                        continue

                    gray_cabeca = cv2.cvtColor(recorte_cabeca, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(
                        gray_cabeca,
                        scaleFactor=1.15,
                        minNeighbors=5,
                        minSize=(55, 55),
                    )

                    for (fx, fy, fw, fh) in faces:
                        x1 = px1 + fx
                        y1 = py1 + fy
                        x2 = x1 + fw
                        y2 = y1 + fh

                        if not rosto_bem_enquadrado(x1, y1, x2, y2, larg_f, alt_f):
                            continue

                        rostos_analisados += 1
                        rosto_bgr = frame[y1:y2, x1:x2]
                        emocao_bruta, score, metricas = classificar_emocao_leve(rosto_bgr)
                        historico_emocoes.append(emocao_bruta)
                        emocao_estavel = max(
                            set(historico_emocoes), key=historico_emocoes.count
                        )
                        desenhar_deteccao_rosto(
                            frame, x1, y1, x2, y2, emocao_estavel, score, metricas
                        )

            if rostos_analisados == 0:
                gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray_full,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(60, 60),
                )
                for (x1, y1, w, h) in faces:
                    x2, y2 = x1 + w, y1 + h
                    if not rosto_bem_enquadrado(x1, y1, x2, y2, larg_f, alt_f):
                        continue

                    rostos_analisados += 1
                    rosto_bgr = frame[y1:y2, x1:x2]
                    emocao_bruta, score, metricas = classificar_emocao_leve(rosto_bgr)
                    historico_emocoes.append(emocao_bruta)
                    emocao_estavel = max(
                        set(historico_emocoes), key=historico_emocoes.count
                    )
                    desenhar_deteccao_rosto(
                        frame, x1, y1, x2, y2, emocao_estavel, score, metricas
                    )

            agora = time.perf_counter()
            dt = agora - tempo_anterior
            fps = (1.0 / dt) if dt > 0 else 0.0
            tempo_anterior = agora

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Rostos: {rostos_analisados}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 212, 255),
                2,
            )

            cv2.imshow("YOLO + Emocoes (1 CPU)", frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detectar_emocoes_camera(
        indice_camera=0,
        modelo_yolo="yolov8n.pt",
        tamanho_img=416,
        conf_yolo=0.40,
    )