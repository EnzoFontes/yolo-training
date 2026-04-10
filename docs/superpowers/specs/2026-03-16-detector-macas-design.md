# Detector de Maçãs com YOLOv8 — Spec de Design

**Data**: 2026-03-16
**Status**: Aprovado

## Objetivo

Construir um sistema de detecção de maçãs usando YOLOv8s que:
1. Treina com ~100 imagens anotadas de maçãs (Roboflow)
2. Valida a detecção em um vídeo real (~15s) de maçãs
3. Testa que o modelo **não** identifica outras frutas como maçãs (falsos positivos)

Todo o projeto é em português.

## Decisões Técnicas

| Decisão | Escolha | Motivo |
|---------|---------|--------|
| Versão YOLO | YOLOv8 | Moderno, boa API Python, documentação extensa |
| Tamanho do modelo | YOLOv8s (Small) | Equilíbrio velocidade/precisão para aprendizado |
| Fonte do dataset | Roboflow Universe | Anotações profissionais prontas em formato YOLO |
| Imagens de treino | ~100 | Suficiente para projeto de aprendizado |
| Vídeo de validação | ~15s (YouTube) | Curto o suficiente para teste rápido |
| Outras frutas para teste | ~20 imagens | 5 imagens cada de banana, laranja, pêra, uva |
| Hardware | Auto-detect CPU/GPU | Funciona em qualquer máquina |
| Download de imagens | `icrawler` | Mantido ativamente, suporta Bing/Google |
| Confiança mínima | 0.25 (detecção), 0.5 (sucesso) | 0.25 é o default do ultralytics |

## Estrutura do Projeto

```
Yolo-Treinamento/
├── dados/
│   ├── treino/
│   │   ├── images/
│   │   └── labels/
│   ├── validacao/
│   │   ├── images/
│   │   └── labels/
│   ├── video_teste/
│   └── outras_frutas/
├── resultados/
├── docs/
├── config.yaml
├── .gitignore
├── .env                 # Roboflow API key (NÃO commitado)
├── 01_baixar_dataset.py
├── 02_baixar_video.py
├── 03_baixar_outras_frutas.py
├── 04_treinar.py
├── 05_validar_video.py
├── 06_testar_outras_frutas.py
└── requirements.txt
```

## Notas de Execução

- **Todos os scripts devem ser executados a partir da raiz do projeto** (`Yolo-Treinamento/`)
- **Python 3.8+** é necessário (recomendado 3.10+)
- O `config.yaml` usa caminho absoluto gerado em runtime pelo script de treino
- Cada script verifica se seus dados de entrada existem antes de rodar
- Cada script imprime progresso no console

## Configuração — API Key do Roboflow

- Criar arquivo `.env` na raiz com: `ROBOFLOW_API_KEY=sua_chave_aqui`
- Obter chave gratuita em https://app.roboflow.com/settings/api
- O `.env` está no `.gitignore` e nunca é commitado

## Scripts — Detalhamento

### 01_baixar_dataset.py
- Usa a API do Roboflow (`roboflow` package) para baixar dataset público de maçãs
- Carrega API key do `.env` via `python-dotenv`
- Formato de saída: YOLOv8 (imagens + labels TXT com bounding boxes)
- Reorganiza pastas do Roboflow para a estrutura `dados/treino/` e `dados/validacao/`
- Verifica se dados já existem antes de re-baixar

### 02_baixar_video.py
- Usa `yt-dlp` para baixar vídeo curto de maçãs do YouTube
- Formato: MP4, resolução 720p max
- Salva em `dados/video_teste/`
- Fallback: se download falhar, imprime instrução para baixar manualmente

### 03_baixar_outras_frutas.py
- Usa `icrawler` (BingImageCrawler) para baixar imagens de:
  - Banana (~5 imagens)
  - Laranja (~5 imagens)
  - Pêra (~5 imagens)
  - Uva (~5 imagens)
- Salva em `dados/outras_frutas/{fruta}/`
- Verifica se imagens já existem antes de re-baixar

### 04_treinar.py
- Carrega YOLOv8s pré-treinado (`yolov8s.pt`)
- Treina com o dataset de maçãs com early stopping (patience=10, max 100 epochs)
- Detecção automática de dispositivo (CPU ou GPU CUDA)
- Usa `model.train(project='resultados', name='train')` para salvar em `resultados/train/`
- Gera `config.yaml` com caminho absoluto em runtime antes de treinar

### 05_validar_video.py
- Carrega o modelo treinado (`resultados/train/weights/best.pt`)
- Processa o vídeo frame a frame
- Desenha bounding boxes nas maçãs detectadas (conf >= 0.25)
- Codec de saída: `mp4v` (compatível cross-platform)
- Salva vídeo de saída em `resultados/video_resultado.mp4`
- Imprime estatísticas (total de detecções, confiança média)

### 06_testar_outras_frutas.py
- Carrega o modelo treinado
- Roda detecção em cada imagem de `dados/outras_frutas/` (conf >= 0.25)
- Conta detecções por fruta e gera relatório
- Salva imagens anotadas em `resultados/teste_outras_frutas/`
- Critério de sucesso: < 5% das imagens com detecção falsa

## config.yaml (gerado em runtime pelo script 04)

```yaml
path: /caminho/absoluto/para/dados
train: treino/images
val: validacao/images

names:
  0: maca
```

Nota: `maca` sem acento é intencional para evitar problemas de encoding nos labels.

## Dependências (requirements.txt)

```
ultralytics>=8.0.0
roboflow
yt-dlp
icrawler
opencv-python
python-dotenv
```

## .gitignore

```
dados/
resultados/
*.pt
.env
__pycache__/
```

## Saídas Esperadas

1. **Modelo treinado**: `resultados/train/weights/best.pt`
2. **Métricas**: mAP, precision, recall (em `resultados/train/`)
3. **Vídeo processado**: `resultados/video_resultado.mp4` com bounding boxes
4. **Relatório de falsos positivos**: imagens de outras frutas com contagem de detecções

## Critérios de Sucesso

- Modelo detecta maçãs no vídeo com confiança > 50%
- Modelo **não** detecta outras frutas como maçãs (taxa de falsos positivos < 5%)
- Limiar de detecção: conf >= 0.25 (default ultralytics)
- Todos os scripts rodam em sequência sem erros
- Saídas são salvas e visualizáveis
