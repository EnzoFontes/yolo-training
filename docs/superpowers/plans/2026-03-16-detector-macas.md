# Detector de Maçãs com YOLOv8 — Plano de Implementação

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an apple detection system using YOLOv8s that trains on Roboflow data, validates on video, and tests for false positives with other fruits.

**Architecture:** Sequential pipeline of 6 Python scripts. Each script handles one phase: data download (3 scripts), training (1), and evaluation (2). Scripts share data via the `dados/` directory and model weights via `resultados/`.

**Tech Stack:** Python 3.8+, ultralytics (YOLOv8), roboflow, yt-dlp, icrawler, opencv-python, python-dotenv

**Spec:** `docs/superpowers/specs/2026-03-16-detector-macas-design.md`

---

## File Map

| File | Responsibility |
|------|---------------|
| `.gitignore` | Exclude data, weights, env |
| `requirements.txt` | All pip dependencies |
| `.env` | Roboflow API key (user creates) |
| `01_baixar_dataset.py` | Download apple dataset from Roboflow |
| `02_baixar_video.py` | Download test video from YouTube |
| `03_baixar_outras_frutas.py` | Download images of other fruits |
| `04_treinar.py` | Train YOLOv8s, generate config.yaml |
| `05_validar_video.py` | Run detection on video, save annotated output |
| `06_testar_outras_frutas.py` | Test model on other fruits, report false positives |

---

## Chunk 1: Configuração do Projeto

### Task 1: Arquivos de configuração base

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`

- [ ] **Step 1: Create `.gitignore`**

```
dados/
resultados/
*.pt
.env
config.yaml
__pycache__/
.roboflow/
```

- [ ] **Step 2: Create `requirements.txt`**

```
ultralytics>=8.0.0
roboflow
yt-dlp
icrawler
opencv-python
python-dotenv
```

- [ ] **Step 3: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: All packages install successfully.

- [ ] **Step 4: Commit**

```bash
git add .gitignore requirements.txt
git commit -m "chore: adiciona gitignore e requirements.txt"
```

---

## Chunk 2: Scripts de Download de Dados

### Task 2: Script para baixar dataset de maçãs (Roboflow)

**Files:**
- Create: `01_baixar_dataset.py`

- [ ] **Step 1: Write the script**

```python
"""
01_baixar_dataset.py
Baixa dataset de maçãs do Roboflow Universe no formato YOLOv8.
Reorganiza para a estrutura dados/treino/ e dados/validacao/.
"""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow


def main():
    load_dotenv()

    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("ERRO: ROBOFLOW_API_KEY nao encontrada!")
        print("Crie um arquivo .env na raiz do projeto com:")
        print("  ROBOFLOW_API_KEY=sua_chave_aqui")
        print("Obtenha sua chave em: https://app.roboflow.com/settings/api")
        return

    raiz = Path(__file__).parent
    dados_dir = raiz / "dados"
    treino_dir = dados_dir / "treino"
    validacao_dir = dados_dir / "validacao"

    # Verifica se dados ja existem
    if treino_dir.exists() and any(treino_dir.rglob("*.*")):
        print("Dataset ja existe em dados/treino/. Pulando download.")
        print(f"  Imagens de treino: {len(list((treino_dir / 'images').glob('*')))}")
        return

    print("Conectando ao Roboflow...")
    rf = Roboflow(api_key=api_key)

    # Dataset publico de macas do Roboflow Universe
    # Busca automaticamente um dataset de "apple detection" disponivel
    print("Baixando dataset de macas...")
    print("NOTA: Se o workspace/projeto abaixo nao funcionar,")
    print("  acesse https://universe.roboflow.com e busque 'apple detection'")
    print("  e substitua os valores abaixo pelo workspace/projeto correto.")
    project = rf.workspace("fruits-datasets-uy3hk").project("apple-detection-5z37o")
    version = project.version(1)
    dataset = version.download("yolov8", location=str(dados_dir / "roboflow_temp"))

    # Reorganizar para estrutura do projeto
    temp_dir = Path(dataset.location)
    print(f"Dataset baixado em: {temp_dir}")

    for split, destino in [("train", treino_dir), ("valid", validacao_dir)]:
        src = temp_dir / split
        if not src.exists():
            print(f"  AVISO: pasta '{split}' nao encontrada no dataset")
            continue

        destino.mkdir(parents=True, exist_ok=True)

        # Copiar images
        src_images = src / "images"
        dst_images = destino / "images"
        if src_images.exists():
            if dst_images.exists():
                shutil.rmtree(dst_images)
            shutil.copytree(src_images, dst_images)
            n_imgs = len(list(dst_images.glob("*")))
            print(f"  {split} -> {destino.name}: {n_imgs} imagens")

        # Copiar labels
        src_labels = src / "labels"
        dst_labels = destino / "labels"
        if src_labels.exists():
            if dst_labels.exists():
                shutil.rmtree(dst_labels)
            shutil.copytree(src_labels, dst_labels)

    # Limpar pasta temporaria
    shutil.rmtree(temp_dir, ignore_errors=True)

    print("\nDataset organizado com sucesso!")
    print(f"  Treino:    {treino_dir}")
    print(f"  Validacao: {validacao_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test the script runs without .env (should show error message)**

Run: `python 01_baixar_dataset.py`
Expected: Prints "ERRO: ROBOFLOW_API_KEY nao encontrada!" and instructions.

- [ ] **Step 3: Commit**

```bash
git add 01_baixar_dataset.py
git commit -m "feat: adiciona script para baixar dataset do Roboflow"
```

---

### Task 3: Script para baixar vídeo de teste

**Files:**
- Create: `02_baixar_video.py`

- [ ] **Step 1: Write the script**

```python
"""
02_baixar_video.py
Baixa video curto de macas do YouTube usando yt-dlp.
"""

import subprocess
import sys
from pathlib import Path


def main():
    raiz = Path(__file__).parent
    video_dir = raiz / "dados" / "video_teste"
    video_dir.mkdir(parents=True, exist_ok=True)

    # Verifica se video ja existe
    videos_existentes = list(video_dir.glob("*.mp4"))
    if videos_existentes:
        print(f"Video ja existe: {videos_existentes[0].name}")
        return

    # URL de video com macas (video curto, livre de direitos)
    # Substitua por outro URL se este nao funcionar
    url = "https://www.youtube.com/shorts/ZjMBz-WCRdI"

    print(f"Baixando video de macas...")
    print(f"  URL: {url}")
    print(f"  Destino: {video_dir}")

    saida = str(video_dir / "macas_teste.mp4")

    cmd = [
        "yt-dlp",
        "--format", "best[height<=720][ext=mp4]/best[height<=720]/best",
        "--output", saida,
        "--no-playlist",
        "--quiet",
        "--progress",
        url,
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"\nVideo baixado com sucesso: {saida}")
    except FileNotFoundError:
        # yt-dlp nao esta no PATH, tenta via python -m
        print("yt-dlp nao encontrado no PATH, tentando via python -m...")
        cmd[0:1] = [sys.executable, "-m", "yt_dlp"]
        try:
            subprocess.run(cmd, check=True)
            print(f"\nVideo baixado com sucesso: {saida}")
        except (subprocess.CalledProcessError, ModuleNotFoundError):
            print("\nERRO: Falha ao baixar o video.")
            print("Alternativas:")
            print("  1. Instale yt-dlp: pip install yt-dlp")
            print("  2. Baixe manualmente um video curto de macas")
            print(f"  3. Salve como: {saida}")
    except subprocess.CalledProcessError:
        print("\nERRO: Falha ao baixar o video.")
        print("Alternativas:")
        print("  1. Tente novamente mais tarde")
        print("  2. Baixe manualmente um video curto de macas")
        print(f"  3. Salve como: {saida}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add 02_baixar_video.py
git commit -m "feat: adiciona script para baixar video de teste"
```

---

### Task 4: Script para baixar imagens de outras frutas

**Files:**
- Create: `03_baixar_outras_frutas.py`

- [ ] **Step 1: Write the script**

```python
"""
03_baixar_outras_frutas.py
Baixa imagens de outras frutas (banana, laranja, pera, uva)
para testar falsos positivos do modelo.
"""

from pathlib import Path

from icrawler.builtin import BingImageCrawler


FRUTAS = {
    "banana": "banana fruit",
    "laranja": "orange fruit",
    "pera": "pear fruit",
    "uva": "grape fruit",
}

IMAGENS_POR_FRUTA = 5


def main():
    raiz = Path(__file__).parent
    frutas_dir = raiz / "dados" / "outras_frutas"

    for nome_pt, termo_busca in FRUTAS.items():
        destino = frutas_dir / nome_pt

        # Verifica se ja tem imagens suficientes
        if destino.exists():
            existentes = list(destino.glob("*.*"))
            if len(existentes) >= IMAGENS_POR_FRUTA:
                print(f"{nome_pt}: ja tem {len(existentes)} imagens. Pulando.")
                continue

        print(f"Baixando {IMAGENS_POR_FRUTA} imagens de {nome_pt}...")
        destino.mkdir(parents=True, exist_ok=True)

        crawler = BingImageCrawler(
            storage={"root_dir": str(destino)},
            log_level=40,  # ERROR only
        )
        crawler.crawl(
            keyword=termo_busca,
            max_num=IMAGENS_POR_FRUTA,
        )

        baixadas = len(list(destino.glob("*.*")))
        print(f"  {nome_pt}: {baixadas} imagens baixadas em {destino}")

    print("\nDownload de outras frutas concluido!")
    total = sum(
        len(list((frutas_dir / f).glob("*.*")))
        for f in FRUTAS
        if (frutas_dir / f).exists()
    )
    print(f"Total: {total} imagens em {frutas_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add 03_baixar_outras_frutas.py
git commit -m "feat: adiciona script para baixar imagens de outras frutas"
```

---

## Chunk 3: Treinamento

### Task 5: Script de treinamento YOLOv8

**Files:**
- Create: `04_treinar.py`

- [ ] **Step 1: Write the script**

```python
"""
04_treinar.py
Treina YOLOv8s para detectar macas usando dataset baixado do Roboflow.
Gera config.yaml com caminho absoluto e salva modelo em resultados/.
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
        "names": {0: "maca"},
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
    modelo = YOLO("yolov8s.pt")

    # Treinar
    print("Iniciando treinamento...")
    resultados_dir = str((raiz / "resultados").resolve())

    modelo.train(
        data=str(config_path.resolve()),
        epochs=100,
        patience=10,  # Early stopping
        batch=-1,  # Auto batch size
        imgsz=640,
        project=resultados_dir,
        name="train",
        exist_ok=True,
        verbose=True,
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
```

- [ ] **Step 2: Verify script syntax**

Run: `python -c "import ast; ast.parse(open('04_treinar.py').read()); print('OK')" `
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add 04_treinar.py
git commit -m "feat: adiciona script de treinamento YOLOv8s"
```

---

## Chunk 4: Validação e Testes

### Task 6: Script de validação com vídeo

**Files:**
- Create: `05_validar_video.py`

- [ ] **Step 1: Write the script**

```python
"""
05_validar_video.py
Roda o modelo treinado em um video de macas e salva o resultado
com bounding boxes desenhados.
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
        print("STATUS: FALHA - Nenhuma maca detectada no video")
    print(f"\nVideo salvo em: {saida_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add 05_validar_video.py
git commit -m "feat: adiciona script de validacao com video"
```

---

### Task 7: Script de teste com outras frutas

**Files:**
- Create: `06_testar_outras_frutas.py`

- [ ] **Step 1: Write the script**

```python
"""
06_testar_outras_frutas.py
Testa o modelo treinado em imagens de outras frutas para verificar
falsos positivos. O modelo NAO deve detectar macas em bananas, laranjas, etc.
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
        print("Execute primeiro: python 04_treinar.py")
        return

    # Verificar imagens
    frutas_dir = raiz / "dados" / "outras_frutas"
    if not frutas_dir.exists():
        print("ERRO: Imagens de outras frutas nao encontradas!")
        print("Execute primeiro: python 03_baixar_outras_frutas.py")
        return

    # Carregar modelo
    print("Carregando modelo...")
    modelo = YOLO(str(modelo_path))

    # Preparar pasta de saida
    saida_dir = raiz / "resultados" / "teste_outras_frutas"
    saida_dir.mkdir(parents=True, exist_ok=True)

    # Processar cada fruta
    total_imagens = 0
    total_falsos_positivos = 0
    relatorio = {}

    extensoes = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")

    for pasta_fruta in sorted(frutas_dir.iterdir()):
        if not pasta_fruta.is_dir():
            continue

        nome_fruta = pasta_fruta.name
        imagens = []
        for ext in extensoes:
            imagens.extend(pasta_fruta.glob(ext))

        if not imagens:
            print(f"\n{nome_fruta}: nenhuma imagem encontrada")
            continue

        print(f"\n{'='*40}")
        print(f"Testando: {nome_fruta.upper()} ({len(imagens)} imagens)")
        print(f"{'='*40}")

        # Pasta de saida por fruta
        saida_fruta = saida_dir / nome_fruta
        saida_fruta.mkdir(parents=True, exist_ok=True)

        falsos = 0
        for img_path in imagens:
            total_imagens += 1

            # Rodar deteccao
            resultados = modelo(str(img_path), conf=0.25, verbose=False)
            boxes = resultados[0].boxes
            n_det = len(boxes)

            if n_det > 0:
                falsos += 1
                total_falsos_positivos += 1
                confs = [f"{c:.2f}" for c in boxes.conf.tolist()]
                print(f"  FALSO POSITIVO: {img_path.name} - {n_det} deteccao(oes), conf={confs}")
            else:
                print(f"  OK: {img_path.name} - nenhuma deteccao")

            # Salvar imagem anotada
            frame_anotado = resultados[0].plot()
            saida_img = saida_fruta / img_path.name
            cv2.imwrite(str(saida_img), frame_anotado)

        relatorio[nome_fruta] = {
            "total": len(imagens),
            "falsos_positivos": falsos,
        }

    # Relatorio final
    print(f"\n{'='*50}")
    print("RELATORIO DE FALSOS POSITIVOS")
    print(f"{'='*50}")

    for fruta, dados in relatorio.items():
        taxa = dados["falsos_positivos"] / max(dados["total"], 1) * 100
        status = "FALHA" if dados["falsos_positivos"] > 0 else "OK"
        print(f"  {fruta:10s}: {dados['falsos_positivos']}/{dados['total']} ({taxa:.0f}%) [{status}]")

    taxa_total = total_falsos_positivos / max(total_imagens, 1) * 100
    print(f"\n  TOTAL:      {total_falsos_positivos}/{total_imagens} ({taxa_total:.1f}%)")

    if taxa_total < 5:
        print(f"\nSTATUS: SUCESSO - Taxa de falsos positivos ({taxa_total:.1f}%) < 5%")
    else:
        print(f"\nSTATUS: FALHA - Taxa de falsos positivos ({taxa_total:.1f}%) >= 5%")

    print(f"\nImagens anotadas salvas em: {saida_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add 06_testar_outras_frutas.py
git commit -m "feat: adiciona script de teste com outras frutas"
```

---

## Chunk 5: Execução End-to-End

### Task 8: Criar .env e executar pipeline completo

- [ ] **Step 1: Ask user for Roboflow API key and create .env**

The user needs to provide their Roboflow API key.
Create `.env` with: `ROBOFLOW_API_KEY=<user's key>`

- [ ] **Step 2: Run 01_baixar_dataset.py**

Run: `python 01_baixar_dataset.py`
Expected: Downloads ~100 apple images into `dados/treino/` and `dados/validacao/`.

- [ ] **Step 3: Run 02_baixar_video.py**

Run: `python 02_baixar_video.py`
Expected: Downloads a video into `dados/video_teste/macas_teste.mp4`.

- [ ] **Step 4: Run 03_baixar_outras_frutas.py**

Run: `python 03_baixar_outras_frutas.py`
Expected: Downloads ~20 images of other fruits into `dados/outras_frutas/`.

- [ ] **Step 5: Run 04_treinar.py**

Run: `python 04_treinar.py`
Expected: Trains model, saves to `resultados/train/weights/best.pt`. May take 5-60 min depending on CPU/GPU.

- [ ] **Step 6: Run 05_validar_video.py**

Run: `python 05_validar_video.py`
Expected: Processes video, saves `resultados/video_resultado.mp4`. Prints detection stats with confidence > 50%.

- [ ] **Step 7: Run 06_testar_outras_frutas.py**

Run: `python 06_testar_outras_frutas.py`
Expected: Tests other fruits, false positive rate < 5%. Saves annotated images.

- [ ] **Step 8: Final commit**

```bash
git commit -m "feat: pipeline completo do detector de macas executado com sucesso"
```

Note: `config.yaml` is in `.gitignore` since it contains machine-specific absolute paths.
