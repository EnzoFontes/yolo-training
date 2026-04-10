"""
01_baixar_dataset.py
Baixa dataset 'Fresh vs Rotten Fruit' do Kaggle e organiza no formato YOLOv8.
Como o dataset original e de classificacao (sem bounding boxes),
gera labels YOLO automaticamente usando a imagem inteira como bbox.

Classes:
  0 = fruta_fresca
  1 = fruta_podre
"""

import random
import shutil
from pathlib import Path

import cv2


# Mapeamento: subpasta -> classe YOLO
CLASSES = {"Fresh": 0, "Rotten": 1}
FRUTAS = ["Apple", "Banana", "Strawberry"]
SPLIT_TREINO = 0.8  # 80% treino, 20% validacao


def gerar_label_yolo(img_path: Path, classe: int, label_path: Path):
    """Gera label YOLO com bbox cobrindo a fruta (centro da imagem, 80% do tamanho)."""
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    # Bbox centralizada cobrindo 80% da imagem (fruta geralmente esta no centro)
    cx, cy = 0.5, 0.5
    w, h = 0.80, 0.80
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w") as f:
        f.write(f"{classe} {cx} {cy} {w} {h}\n")
    return True


def main():
    raiz = Path(__file__).parent
    dados_dir = raiz / "dados"
    treino_dir = dados_dir / "treino"
    validacao_dir = dados_dir / "validacao"

    # Verifica se dados ja existem
    if treino_dir.exists() and any((treino_dir / "images").glob("*")):
        n = len(list((treino_dir / "images").glob("*")))
        print(f"Dataset ja existe em dados/treino/ ({n} imagens). Pulando.")
        return

    # Localizar dataset Kaggle baixado
    kaggle_dir = dados_dir / "kaggle_temp" / "Fruit Freshness Dataset" / "Fruit Freshness Dataset"
    if not kaggle_dir.exists():
        print("ERRO: Dataset Kaggle nao encontrado!")
        print("Baixe primeiro com:")
        print("  python -c \"from kaggle.api.kaggle_api_extended import KaggleApi; "
              "api = KaggleApi(); api.authenticate(); "
              "api.dataset_download_files('abdulrafeyyashir/fresh-vs-rotten-fruit-images', "
              "path='dados/kaggle_temp', unzip=True)\"")
        return

    # Coletar todas as imagens com suas classes
    todas_imagens = []  # lista de (caminho, classe_id, nome_fruta)
    for fruta in FRUTAS:
        for estado, classe_id in CLASSES.items():
            pasta = kaggle_dir / fruta / estado
            if not pasta.exists():
                print(f"  AVISO: {pasta} nao encontrada")
                continue
            for img_path in sorted(pasta.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                    todas_imagens.append((img_path, classe_id, fruta, estado))

    print(f"Total de imagens encontradas: {len(todas_imagens)}")

    # Shuffle e split
    random.seed(42)
    random.shuffle(todas_imagens)
    n_treino = int(len(todas_imagens) * SPLIT_TREINO)
    split_treino = todas_imagens[:n_treino]
    split_val = todas_imagens[n_treino:]

    # Processar cada split
    for nome_split, imagens, destino in [
        ("treino", split_treino, treino_dir),
        ("validacao", split_val, validacao_dir),
    ]:
        img_dir = destino / "images"
        lbl_dir = destino / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        contagem = {0: 0, 1: 0}
        for i, (src_path, classe_id, fruta, estado) in enumerate(imagens):
            # Nome unico para evitar colisoes
            novo_nome = f"{fruta}_{estado}_{i:04d}{src_path.suffix.lower()}"
            dst_img = img_dir / novo_nome
            dst_lbl = lbl_dir / (novo_nome.rsplit(".", 1)[0] + ".txt")

            # Copiar imagem
            shutil.copy2(src_path, dst_img)

            # Gerar label YOLO
            if gerar_label_yolo(dst_img, classe_id, dst_lbl):
                contagem[classe_id] += 1

        print(f"\n{nome_split.upper()}:")
        print(f"  Total: {len(imagens)} imagens")
        print(f"  Frescas:  {contagem[0]}")
        print(f"  Podres:   {contagem[1]}")

    # Limpar pasta temporaria
    shutil.rmtree(dados_dir / "kaggle_temp", ignore_errors=True)

    print("\nDataset organizado com sucesso!")
    print(f"  Treino:    {treino_dir}")
    print(f"  Validacao: {validacao_dir}")
    print(f"  Classes: 0=fruta_fresca, 1=fruta_podre")


if __name__ == "__main__":
    main()
