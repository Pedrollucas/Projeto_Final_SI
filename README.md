# Reconhecimento de Expressões Faciais no RAF-DB

Projeto da disciplina **Sistemas Inteligentes** que utiliza uma Rede Neural Convolucional (CNN) para reconhecer sete expressões faciais em imagens do conjunto de dados RAF-DB.

## Equipe

- [pehandrade](https://github.com/pehandrade)
- [Pedrollucas](https://github.com/Pedrollucas)
- [NattanFerreira](https://github.com/NattanFerreira)
- [August0n3](https://github.com/August0n3)

## Sobre o Projeto

A aplicação utiliza imagens faciais em escala de cinza, com resolução de 75 × 75 pixels, para classificar as emoções:

- Raiva
- Nojo
- Medo
- Felicidade
- Neutro
- Tristeza
- Surpresa

O projeto contém o treinamento da CNN em um notebook e uma aplicação que usa a câmera do computador para realizar o reconhecimento em tempo real.

O modelo alcançou **94,19% de acurácia** no conjunto de teste.

O modelo treinado está disponível no repositório como `emotion_cnn.keras`.

## Tecnologias

- Python
- TensorFlow/Keras
- OpenCV
- NumPy
- Jupyter Notebook

## Arquivos

```text
emocoes_RAF_DB_cnn.ipynb  # Treinamento e avaliação da CNN
emotion_cam.py            # Reconhecimento pela câmera
emotion_cnn.keras         # Modelo treinado
requirements.txt          # Dependências principais
README.md                 # Documentação
```

## Como Executar

### 1. Criar o ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Treinar o modelo

Abra o arquivo `emocoes_RAF_DB_cnn.ipynb` no Jupyter Notebook ou Google Colab e execute todas as células.

Essa etapa é opcional, pois o modelo treinado já está disponível no repositório como `emotion_cnn.keras`.

### 4. Executar o reconhecimento pela câmera

Com o arquivo `emotion_cnn.keras` na raiz do projeto, execute:

```bash
python emotion_cam.py
```

Pressione **Q** para encerrar.
