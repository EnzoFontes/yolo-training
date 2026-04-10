"""
04_treinar.py
Treina YOLOv8n para detectar frutas frescas vs podres.
Gera config.yaml com caminho absoluto e salva modelo em resultados/.
Classes: 0=fruta_fresca, 1=fruta_podre
"""

from pathlib import Path

import yaml
from ultralytics import YOLO


def gerar_config(raiz: Path) -> Path:
    """Gera config.yaml com caminho absoluto para os dados."""
    dados_dir = raiz / "dados"
    config_path = raiz / "config.yaml"

    config = {
        "path": str(dados_dir.resolve()),
        "train": "treino/images",
        "val": "validacao/images",
        "names": {0: "fruta_fresca", 1: "fruta_podre"},
    }

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"Config gerado: {config_path}")
    print(f"  Dados: {dados_dir.resolve()}")
    return config_path


def main():
    raiz = Path(__file__).parent
    treino_dir = raiz / "dados" / "treino" / "images"
    validacao_dir = raiz / "dados" / "validacao" / "images"

    # Verificar se dados existem
    if not treino_dir.exists() or not any(treino_dir.iterdir()):
        print("ERRO: Dados de treino nao encontrados!")
        print("Execute primeiro: python 01_baixar_dataset.py")
        return

    n_treino = len(list(treino_dir.glob("*")))
    n_val = len(list(validacao_dir.glob("*"))) if validacao_dir.exists() else 0
    print(f"Imagens de treino:    {n_treino}")
    print(f"Imagens de validacao: {n_val}")

    # Gerar config com caminho absoluto
    config_path = gerar_config(raiz)

    # Carregar modelo pre-treinado
    print("\nCarregando YOLOv8s pre-treinado...")
    modelo = YOLO("yolov8n.pt")  # Nano: mais leve para CPU

    # Treinar
    print("Iniciando treinamento...")
    resultados_dir = str((raiz / "resultados").resolve())

    modelo.train(
        data=str(config_path.resolve()),
        epochs=20,
        patience=10,  # Early stopping
        batch=8,  # Batch size fixo para evitar crash em CPU
        imgsz=640,
        project=resultados_dir,
        name="train",
        exist_ok=True,
        verbose=True,
        workers=0,  # Evita problemas de multiprocessing no Windows
    )

    # Verificar modelo salvo
    best_pt = raiz / "resultados" / "train" / "weights" / "best.pt"
    if best_pt.exists():
        print(f"\nModelo treinado salvo em: {best_pt}")
        print("Treinamento concluido com sucesso!")
    else:
        print("\nAVISO: Arquivo best.pt nao encontrado no caminho esperado.")
        print("Verifique a pasta resultados/ para encontrar os pesos.")


if __name__ == "__main__":
    main()
