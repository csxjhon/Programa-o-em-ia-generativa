import gc
import os
import threading

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO

torch.set_num_threads(1)

GRUPO_POR_CLASSE_ID = {
    0: "pessoa",
    2: "carro",
    14: "animal",
    15: "animal",
    16: "animal",
    17: "animal",
    18: "animal",
    19: "animal",
    20: "animal",
    21: "animal",
    22: "animal",
    23: "animal",
}

CORES_GRUPO = {
    "pessoa": (0, 200, 0),
    "carro": (255, 140, 0),
    "animal": (0, 180, 255),
}


class AppDeteccao:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Detector de Objetos em 1 CPU — Pessoa, Carro e Animal")
        self.root.geometry("1120x700")
        self.root.minsize(900, 560)

        self.caminho_imagem: str | None = "images.jpg" if os.path.exists("images.jpg") else None
        self.imagem_anotada_bgr = None
        self.photo_preview = None

        self._montar_ui()
        if self.caminho_imagem:
            self.lbl_arquivo.config(text=f"Arquivo: {self.caminho_imagem}")
            self._exibir_imagem_bgr(cv2.imread(self.caminho_imagem))

    def _montar_ui(self) -> None:
        painel_esq = ttk.Frame(self.root, padding=14, width=300)
        painel_esq.pack(side=tk.LEFT, fill=tk.Y)
        painel_esq.pack_propagate(False)

        ttk.Label(painel_esq, text="Configurações", font=("Segoe UI", 13, "bold")).pack(
            anchor=tk.W, pady=(0, 10)
        )

        ttk.Button(painel_esq, text="Selecionar Imagem...", command=self._escolher_imagem).pack(
            fill=tk.X, pady=(0, 6)
        )
        self.lbl_arquivo = ttk.Label(
            painel_esq, text="Nenhuma imagem selecionada", wraplength=270, foreground="#555555"
        )
        self.lbl_arquivo.pack(anchor=tk.W, pady=(0, 12))

        ttk.Label(painel_esq, text="Modelo YOLO").pack(anchor=tk.W)
        self.combo_modelo = ttk.Combobox(
            painel_esq, values=["yolo11n.pt", "yolov8n.pt"], state="readonly"
        )
        self.combo_modelo.set("yolo11n.pt")
        self.combo_modelo.pack(fill=tk.X, pady=(2, 10))

        ttk.Label(painel_esq, text="Confiança mínima").pack(anchor=tk.W)
        self.var_conf = tk.DoubleVar(value=0.25)
        ttk.Scale(
            painel_esq, from_=0.10, to=0.90, variable=self.var_conf, orient=tk.HORIZONTAL
        ).pack(fill=tk.X, pady=(2, 10))

        ttk.Label(painel_esq, text="IOU (NMS)").pack(anchor=tk.W)
        self.var_iou = tk.DoubleVar(value=0.50)
        ttk.Scale(
            painel_esq, from_=0.20, to=0.80, variable=self.var_iou, orient=tk.HORIZONTAL
        ).pack(fill=tk.X, pady=(2, 10))

        ttk.Label(painel_esq, text="Resolução (imgsz)").pack(anchor=tk.W)
        self.combo_imgsz = ttk.Combobox(
            painel_esq, values=["480", "640", "960"], state="readonly"
        )
        self.combo_imgsz.set("960")
        self.combo_imgsz.pack(fill=tk.X, pady=(2, 14))

        self.btn_executar = ttk.Button(
            painel_esq, text="Executar Detecção", command=self._iniciar_deteccao
        )
        self.btn_executar.pack(fill=tk.X, pady=(0, 6))

        self.btn_salvar = ttk.Button(
            painel_esq,
            text="Salvar Imagem Anotada...",
            command=self._salvar_imagem,
            state=tk.DISABLED,
        )
        self.btn_salvar.pack(fill=tk.X, pady=(0, 14))

        self.lbl_status = ttk.Label(
            painel_esq, text="Pronto.", wraplength=270, font=("Segoe UI", 9, "bold")
        )
        self.lbl_status.pack(anchor=tk.W, pady=(0, 8))

        self.txt_resumo = tk.Text(painel_esq, height=11, width=32, state=tk.DISABLED, wrap=tk.WORD)
        self.txt_resumo.pack(fill=tk.BOTH, expand=True)

        painel_dir = ttk.Frame(self.root, padding=10)
        painel_dir.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(painel_dir, bg="#18181b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redesenhar_preview())

    def _escolher_imagem(self) -> None:
        caminho = filedialog.askopenfilename(
            title="Escolha uma imagem",
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos os arquivos", "*.*")],
        )
        if not caminho:
            return
        img = cv2.imread(caminho)
        if img is None:
            messagebox.showerror("Erro", "Não foi possível abrir a imagem selecionada.")
            return
        self.caminho_imagem = caminho
        self.imagem_anotada_bgr = None
        self.btn_salvar.config(state=tk.DISABLED)
        self.lbl_arquivo.config(text=f"Arquivo: {os.path.basename(caminho)}")
        self._exibir_imagem_bgr(img)

    def _iniciar_deteccao(self) -> None:
        if not self.caminho_imagem or not os.path.exists(self.caminho_imagem):
            messagebox.showwarning("Aviso", "Selecione uma imagem válida primeiro.")
            return

        self.btn_executar.config(state=tk.DISABLED)
        self.btn_salvar.config(state=tk.DISABLED)
        self.lbl_status.config(text="Processando em 1 CPU...")

        params = (
            self.caminho_imagem,
            self.combo_modelo.get(),
            round(float(self.var_conf.get()), 2),
            round(float(self.var_iou.get()), 2),
            int(self.combo_imgsz.get()),
        )
        threading.Thread(target=self._rodar_modelo, args=params, daemon=True).start()

    def _rodar_modelo(
        self,
        caminho_imagem: str,
        modelo_nome: str,
        confianca_minima: float,
        iou_nms: float,
        imgsz: int,
    ) -> None:
        try:
            imagem = cv2.imread(caminho_imagem)
            if imagem is None:
                raise FileNotFoundError(f"Imagem não encontrada ou inválida: {caminho_imagem}")

            modelo = YOLO(modelo_nome)
            classes_alvo = list(GRUPO_POR_CLASSE_ID.keys())

            resultados = modelo.predict(
                source=imagem,
                classes=classes_alvo,
                conf=confianca_minima,
                iou=iou_nms,
                imgsz=imgsz,
                device="cpu",
                verbose=False,
            )

            resumo = {
                "pessoa": {"presente": False, "quantidade": 0, "confiancas": []},
                "carro": {"presente": False, "quantidade": 0, "confiancas": []},
                "animal": {"presente": False, "quantidade": 0, "confiancas": []},
            }

            total_objetos = 0
            boxes = resultados[0].boxes

            if boxes is not None:
                for box in boxes:
                    classe_id = int(box.cls[0].item())
                    grupo = GRUPO_POR_CLASSE_ID.get(classe_id)
                    if not grupo:
                        continue

                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    resumo[grupo]["presente"] = True
                    resumo[grupo]["quantidade"] += 1
                    resumo[grupo]["confiancas"].append(round(conf, 3))
                    total_objetos += 1

                    cor = CORES_GRUPO[grupo]
                    cv2.rectangle(imagem, (x1, y1), (x2, y2), cor, 2)
                    texto = f"{grupo} {conf:.2f}"
                    cv2.putText(
                        imagem,
                        texto,
                        (x1, max(y1 - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        cor,
                        1,
                    )

            del resultados
            del modelo
            gc.collect()

            self.root.after(0, self._finalizar_ui, imagem, resumo, total_objetos, None)
        except Exception as exc:
            self.root.after(0, self._finalizar_ui, None, None, 0, str(exc))

    def _finalizar_ui(self, imagem, resumo, total_objetos: int, erro: str | None) -> None:
        self.btn_executar.config(state=tk.NORMAL)

        if erro:
            self.lbl_status.config(text="Erro na execução.")
            messagebox.showerror("Erro", erro)
            return

        self.imagem_anotada_bgr = imagem
        self.btn_salvar.config(state=tk.NORMAL)
        self.lbl_status.config(text=f"Concluído! Total: {total_objetos}")

        linhas = []
        for cat, dados in resumo.items():
            linhas.append(
                f"{cat.capitalize()}: presente={dados['presente']} | "
                f"qtd={dados['quantidade']} | confs={dados['confiancas']}"
            )
        linhas.append(f"\nTotal de objetos detectados: {total_objetos}")

        self.txt_resumo.config(state=tk.NORMAL)
        self.txt_resumo.delete("1.0", tk.END)
        self.txt_resumo.insert(tk.END, "\n".join(linhas))
        self.txt_resumo.config(state=tk.DISABLED)

        self._exibir_imagem_bgr(imagem)

    def _exibir_imagem_bgr(self, img_bgr) -> None:
        self._img_atual_bgr = img_bgr
        self._redesenhar_preview()

    def _redesenhar_preview(self) -> None:
        img_bgr = getattr(self, "_img_atual_bgr", None)
        if img_bgr is None:
            return

        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        escala = min(cw / pil_img.width, ch / pil_img.height, 1.0)
        novo_w = max(int(pil_img.width * escala), 1)
        novo_h = max(int(pil_img.height * escala), 1)

        redimensionada = pil_img.resize((novo_w, novo_h), Image.Resampling.LANCZOS)
        self.photo_preview = ImageTk.PhotoImage(redimensionada)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo_preview, anchor=tk.CENTER)

    def _salvar_imagem(self) -> None:
        if self.imagem_anotada_bgr is None:
            return
        caminho_saida = filedialog.asksaveasfilename(
            title="Salvar imagem anotada",
            initialfile="resultado_images.jpg",
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if caminho_saida:
            cv2.imwrite(caminho_saida, self.imagem_anotada_bgr)
            messagebox.showinfo("Salvo", f"Imagem salva em:\n{caminho_saida}")


if __name__ == "__main__":
    root = tk.Tk()
    AppDeteccao(root)
    root.mainloop()