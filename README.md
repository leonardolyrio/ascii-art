# ASCII Art 3D — Animações em Tempo Real (Reels 9:16)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized%203D-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pygame-ce](https://img.shields.io/badge/pygame--ce-2.5%2B-44B78B?style=for-the-badge)
![FFmpeg](https://img.shields.io/badge/FFmpeg-1080x1920%20Export-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

Coleção de animações **3D procedurais em ASCII e Micro-ASCII** feitas do zero em **Python + NumPy + pygame-ce**, sem modelos externos ou shaders OpenGL. Cada projeto foi projetado no formato vertical **9:16 (`1080×1920`)** com efeito *double-bloom*, partículas em tempo real e um painel inferior mostrando o próprio código-fonte rolando durante a execução.

---

## Prévia das Animações

| **Gargantua (Buraco Negro)** | **Trenó do Papai Noel** | **Globo de Neve 3D** |
| :---: | :---: | :---: |
| <img src="gargantua/preview.gif" width="240" alt="Gargantua Preview" /> | <img src="santa_sleigh/preview.gif" width="240" alt="Santa Sleigh Preview" /> | <img src="snow_globe/preview.gif" width="240" alt="Snow Globe Preview" /> |
| [`gargantua/gargantua.py`](gargantua/gargantua.py) | [`santa_sleigh/santa_sleigh.py`](santa_sleigh/santa_sleigh.py) | [`snow_globe/snow_globe.py`](snow_globe/snow_globe.py) |

---

## O que tem em cada projeto

### 1. `gargantua/` — Buraco Negro (estilo Interestelar)
- **Ray tracing:** o código segue os raios de luz ao redor do buraco negro. A sombra, o disco curvado por cima dela e os arcos de lente gravitacional saem desse cálculo, com ajustes artísticos de cor, brilho e formato.
- **Formação rápida:** começa num anel fino de luz e abre o disco de acreção inclinado em menos de 3 segundos (loop de 12 s).
- **Motor separado:** `gargantua.py` usa o `ascii_engine.py` da mesma pasta (renderização, bloom, painel de código e export).
- **Versão anterior:** o shader analítico original continua em [`gargantua/classic/`](gargantua/classic/black_hole.py).

### 2. `santa_sleigh/` — Trenó com Renas & Floresta
- **Céu noturno e lua crescente 3D:** estrelas cintilantes, neve caindo devagar e uma floresta de **13 pinheiros em camadas** + vegetação sobre colinas nevadas na base.
- **Trenó e renas animadas:** trenó vermelho e dourado com saco de presentes e Papai Noel, puxado por duas renas com pernas galopando em tempo real e o nariz brilhante do Rudolph na frente.
- **Poeira estelar:** rastro dourado contínuo atrás dos patins do trenó usando buffer de *trail*.

### 3. `snow_globe/` — Globo de Neve Natalino
- **Construção em camadas por linha do tempo:** a base de madeira e ouro sobe primeiro, depois crescem o pinheiro decorado e a casinha com janela acesa, a cúpula de vidro com reflexo se fecha por cima e só então a neve e a fumaça da chaminé começam a cair lá dentro.
- **Rajada de neve e mensagem:** vórtex automático (ou sob demanda com a tecla `G`) que gira os flocos em 3D dentro da esfera, encerrando com `"M E R R Y   C H R I S T M A S   <3"` digitado abaixo da base.

---

## Como funciona por baixo dos panos

> O fluxo abaixo vale para o trenó, o globo de neve e o Gargantua clássico. O Gargantua atual traça os raios uma vez por tamanho de grade e anima só a luz do disco.

Toda a cena é calculada frame a frame em **30 FPS** usando álgebra linear vetorizada em NumPy e convertida para caracteres antes de ir para a tela:

```mermaid
flowchart LR
    A["Geometria 3D / Shader (NumPy)"] --> B["Projeção Perspectiva + Z-Buffer"]
    B --> C["Detecção de Bordas e Rampas ASCII"]
    C --> D["Rasterização Vetorizada (surfarray)"]
    D --> E["Trail + Double Bloom (pygame-ce)"]
    E --> F["Painel Inferior (CodeScroller 9:16)"]
    F --> G["Janela 540x960 ou Export MP4 1080x1920 (FFmpeg)"]

```

1. **Geometria Procedural / Shader Analítico:** cilindros, cones, esferas e campos de plasma são gerados com equações paramétricas (`np.meshgrid`) sem carregar arquivos `.obj` ou texturas.
2. **Projeção e Z-Buffer:** os pontos 3D são ordenados de trás para frente (`np.argsort(-z)`) garantindo oclusão correta entre objetos (e transparência seletiva na cúpula de vidro do globo).
3. **Escolha de Caracteres:** bordas detectadas por vizinhança recebem traços direcionais (`|`, `-`, `_`, `/`, `\`), enquanto áreas sólidas escolhem caracteres da rampa tonal conforme a iluminação (`N @ light_dir`).
4. **Renderização sem Loops + Bloom:** no Micro-ASCII, uma matriz de máscaras `(95, ch, cw)` rasteriza mais de 10 mil caracteres de uma vez via `pygame.surfarray`. Duas passagens de `smoothscale` com `BLEND_ADD` criam o brilho suave.
5. **Painel de Código (`CodeScroller`):** lê o próprio arquivo `.py` em execução, aplica coloração de sintaxe e faz a rolagem com recorte (`set_clip`) e degradê nas bordas.

---

## Pré-requisitos

* **Python 3.10+**
* **NumPy** e **pygame-ce**
* **FFmpeg** no `PATH` *(opcional — necessário apenas para exportar vídeos `.mp4` com `--export`)*

---

## Instalação e Execução Local

### 1. Clonar o repositório e instalar dependências

```bash
git clone https://github.com/leonardolyrio/ascii-art.git
cd ascii-art
pip install -r requirements.txt

```

### 2. Rodar a prévia interativa (janela 9:16)

```bash
# Buraco Negro (Gargantua)
python gargantua/gargantua.py

# Trenó do Papai Noel
python santa_sleigh/santa_sleigh.py

# Globo de Neve
python snow_globe/snow_globe.py

```

**Controles durante a execução:**

* `Space` — Pausar / Retomar
* `R` — Reiniciar animação do zero
* `G` *(Globo de Neve)* — Sacudir a neve manualmente
* `F` *(Trenó)* — Soltar rajada extra de poeira estelar
* `S` — Salvar screenshot `.png`
* `Esc` — Fechar

### 3. Exportar vídeo em Full HD Vertical (`1080×1920`, H.264)

Se ainda não tiver o FFmpeg no Windows, instale com `winget install Gyan.FFmpeg` e reabra o terminal. Depois, rode:

```bash
python gargantua/gargantua.py --export gargantua_reels.mp4
python santa_sleigh/santa_sleigh.py --export santa_sleigh_reels.mp4
python snow_globe/snow_globe.py --export merry_christmas_reels.mp4

```

---

## Estrutura de Pastas

```text
ascii-art/
├── gargantua/
│   ├── classic/              # versão anterior
│   │   ├── black_hole.py
│   │   ├── gargantua_reels.mp4
│   │   └── preview.gif
│   ├── ascii_engine.py
│   ├── gargantua.py
│   ├── gargantua_reels.mp4
│   └── preview.gif
├── santa_sleigh/
│   ├── santa_sleigh.py
│   ├── santa_sleigh_reels.mp4
│   └── preview.gif
├── snow_globe/
│   ├── snow_globe.py
│   ├── merry_christmas_reels.mp4
│   └── preview.gif
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md

```

---

## Licença

Este projeto está sob a licença **MIT**. Consulte o arquivo [`LICENSE`](LICENSE) para mais detalhes (`Copyright (c) 2026 Leonardo Lyrio`).