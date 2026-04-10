"""
02_baixar_video.py
Cria um video de demonstracao misturando imagens de frutas frescas e podres
do dataset de validacao. Cada imagem aparece por alguns frames.
"""

import random
from pathlib import Path

import cv2


def main():
    raiz = Path(__file__).parent
    video_dir = raiz / "dados" / "video_teste"
    video_dir.mkdir(parents=True, exist_ok=True)

    saida = video_dir / "frutas_teste.mp4"

    # Verifica se video ja existe
    if saida.exists():
        print(f"Video ja existe: {saida.name}")
        return

    # Usar imagens de validacao como fonte do video
    val_dir = raiz / "dados" / "validacao" / "images"
    if not val_dir.exists():
        print("ERRO: Imagens de validacao nao encontradas!")
        print("Execute primeiro: python 01_baixar_dataset.py")
        return

    extensoes = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    imagens = []
    for ext in extensoes:
        imagens.extend(val_dir.glob(ext))

    if not imagens:
        print("ERRO: Nenhuma imagem encontrada em dados/validacao/images/")
        return

    # Selecionar imagens para o video (mix de frescas e podres)
    random.seed(42)
    frescas = [i for i in imagens if "Fresh" in i.name]
    podres = [i for i in imagens if "Rotten" in i.name]

    # Pegar ate 10 de cada
    sel_frescas = random.sample(frescas, min(10, len(frescas)))
    sel_podres = random.sample(podres, min(10, len(podres)))
    selecionadas = sel_frescas + sel_podres
    random.shuffle(selecionadas)

    print(f"Criando video de teste com {len(selecionadas)} imagens...")
    print(f"  Frescas: {len(sel_frescas)}, Podres: {len(sel_podres)}")

    # Configurar video
    fps = 2
    tamanho = (640, 640)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(saida), fourcc, fps, tamanho)

    for i, img_path in enumerate(selecionadas):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  AVISO: Nao foi possivel ler {img_path.name}")
            continue

        img_resized = cv2.resize(img, tamanho)

        # Adicionar texto indicando se e fresca ou podre
        estado = "FRESCA" if "Fresh" in img_path.name else "PODRE"
        cor = (0, 255, 0) if estado == "FRESCA" else (0, 0, 255)
        cv2.putText(img_resized, estado, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, cor, 2)

        # Escrever frame 3 vezes (1.5s por imagem a 2fps)
        for _ in range(3):
            writer.write(img_resized)

        print(f"  [{i+1}/{len(selecionadas)}] {img_path.name} ({estado})")

    writer.release()

    # Verificar
    cap = cv2.VideoCapture(str(saida))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duracao = total_frames / fps
    cap.release()

    print(f"\nVideo criado com sucesso!")
    print(f"  Arquivo: {saida}")
    print(f"  Frames: {total_frames}")
    print(f"  Duracao: {duracao:.1f}s")


if __name__ == "__main__":
    main()
