import os

# INSTALAR FERRAMENTAS  - > pip install opencv-python ultralytics streamlit

# Restringe threads de bibliotecas numéricas antes de importar torch/ultralytics
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import torch
from ultralytics import YOLO

import streamlit as st

torch.set_num_threads(1)


def detectar_pessoas(
    caminho_imagem: str,
    caminho_saida: str = "resultado_pessoas.jpg",
    confianca_minima: float = 0.45,
) -> int:
    """Detecta pessoas em uma imagem usando YOLOv8n em 1 CPU."""
    if not os.path.exists('img.png'):
        raise FileNotFoundError(f"Imagem não encontrada: {'img.png'}")

    imagem = cv2.imread('img.png')
    if imagem is None:
        raise ValueError(f"Falha ao decodificar a imagem: {'img.png'}")

    # Carrega o modelo leve pré-treinado (baixa automaticamente na primeira execução)
    modelo = YOLO("yolov8n.pt")

    # classes=[0] filtra apenas 'person' no COCO; device='cpu' força execução em CPU
    resultados = modelo.predict(
        source=imagem,
        classes=[0],
        conf=confianca_minima,
        device="cpu",
        verbose=False,
    )

    total_pessoas = 0

    for resultado in resultados:
        for caixa in resultado.boxes:
            total_pessoas += 1
            x1, y1, x2, y2 = map(int, caixa.xyxy[0].tolist())
            conf = float(caixa.conf[0])

            # Desenha bounding box e rótulo com OpenCV
            cv2.rectangle(imagem, (x1, y1), (x2, y2), (0, 220, 120), 2)
            rotulo = f"Pessoa {conf:.2f}"
            (larg_txt, alt_txt), _ = cv2.getTextSize(
                rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            topo_rotulo = max(y1 - alt_txt - 10, 0)

            cv2.rectangle(
                imagem,
                (x1, topo_rotulo),
                (x1 + larg_txt + 8, y1),
                (0, 220, 120),
                -1,
            )
            cv2.putText(
                imagem,
                rotulo,
                (x1 + 4, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

    cv2.imwrite(caminho_saida, imagem)
    return total_pessoas


if __name__ == "__main__":
    imagem_entrada = "entrada.jpg"
    imagem_saida = "saida_pessoas.jpg"

    try:
        quantidade = detectar_pessoas(
            caminho_imagem=imagem_entrada,
            caminho_saida=imagem_saida,
            confianca_minima=0.20,
        )
        st.write(f"Detecção concluída. Pessoas encontradas: {quantidade}")
        st.write(f"Imagem salva em: {imagem_saida}")
    except Exception as erro:
        st.write(f"Erro durante a execução: {erro}")