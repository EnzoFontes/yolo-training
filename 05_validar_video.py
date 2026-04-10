"""
05_validar_video.py
Roda o modelo treinado em um video de frutas frescas/podres
e salva o resultado com bounding boxes desenhados.
"""

from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    raiz = Path(__file__).parent

    # Verificar modelo
    modelo_path = raiz / "resultados" / "train" / "weights" / "best.pt"
    if not modelo_path.exists():
        print("ERRO: Modelo treinado nao encontrado!")
        print(f"  Esperado em: {modelo_path}")
        print("Execute primeiro: python 04_treinar.py")
        return

    # Encontrar video
    video_dir = raiz / "dados" / "video_teste"
    videos = list(video_dir.glob("*.mp4"))
    if not videos:
        print("ERRO: Nenhum video encontrado em dados/video_teste/")
        print("Execute primeiro: python 02_baixar_video.py")
        return

    video_path = videos[0]
    print(f"Video de entrada: {video_path.name}")

    # Carregar modelo
    print("Carregando modelo...")
    modelo = YOLO(str(modelo_path))

    # Abrir video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERRO: Nao foi possivel abrir o video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {largura}x{altura} @ {fps:.1f} FPS, {total_frames} frames")

    # Preparar saida
    saida_dir = raiz / "resultados"
    saida_dir.mkdir(parents=True, exist_ok=True)
    saida_path = saida_dir / "video_resultado.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(saida_path), fourcc, fps, (largura, altura))

    # Processar frames
    total_deteccoes = 0
    soma_confianca = 0.0
    frames_com_deteccao = 0
    frame_num = 0

    print("Processando video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        if frame_num % 10 == 0:
            print(f"  Frame {frame_num}/{total_frames}...")

        # Rodar deteccao
        resultados = modelo(frame, conf=0.25, verbose=False)

        # Desenhar bounding boxes
        frame_anotado = resultados[0].plot()

        # Contabilizar
        boxes = resultados[0].boxes
        n_det = len(boxes)
        if n_det > 0:
            total_deteccoes += n_det
            frames_com_deteccao += 1
            soma_confianca += sum(boxes.conf.tolist())

        writer.write(frame_anotado)

    cap.release()
    writer.release()

    # Relatorio
    print(f"\n{'='*50}")
    print("RESULTADO DA VALIDACAO")
    print(f"{'='*50}")
    print(f"Frames processados:     {frame_num}")
    print(f"Frames com deteccao:    {frames_com_deteccao} ({frames_com_deteccao/max(frame_num,1)*100:.1f}%)")
    print(f"Total de deteccoes:     {total_deteccoes}")
    if total_deteccoes > 0:
        media_conf = soma_confianca / total_deteccoes
        print(f"Confianca media:        {media_conf:.2f}")
        if media_conf >= 0.5:
            print("STATUS: SUCESSO - Confianca media >= 0.50")
        else:
            print("STATUS: ATENCAO - Confianca media < 0.50")
    else:
        print("STATUS: FALHA - Nenhuma fruta detectada no video")
    print(f"\nVideo salvo em: {saida_path}")


if __name__ == "__main__":
    main()
