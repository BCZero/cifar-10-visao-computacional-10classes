# CIFAR-10 Classifier API 🚗✈️🐶

Este projeto apresenta uma API de Visão Computacional desenvolvida para classificar imagens em 10 categorias distintas (avião, automóvel, pássaro, gato, cervo, cão, sapo, cavalo, navio e caminhão). O sistema utiliza uma arquitetura **MobileNetV3** otimizada via Fine-Tuning.

## 🎓 Contexto Acadêmico
Projeto desenvolvido por **Bruno Sampaio**, estudante de **Análise e Desenvolvimento de Sistemas**. O objetivo foi aplicar conceitos de Deep Learning e Transfer Learning em um ambiente produtivo utilizando FastAPI, saindo do ambiente de experimentação (Notebooks) para um serviço escalável.

---

## 🛠️ Tecnologias e Bibliotecas
* **Linguagem:** Python 3.10+
* **Framework Web:** FastAPI (Uvicorn)
* **Deep Learning:** PyTorch
* **Modelos de Visão:** TIMM (PyTorch Image Models)
* **Processamento de Imagem:** Pillow (PIL)

---

## 🚀 O Desafio Técnico: "Filtro de Miopia"
Durante o desenvolvimento, identificamos um fenômeno de **Domain Shift**. O modelo, treinado no dataset CIFAR-10 (resolução nativa de 32x32 pixels), apresentava baixa acurácia ao processar fotos modernas de alta definição, confundindo formas nítidas com categorias incorretas.

**Solução:** Implementamos um pipeline de pré-processamento personalizado que simula a resolução de treinamento:
1.  Redimensionamento da imagem de entrada para 32x32 pixels (destruição controlada de nitidez).
2.  Redimensionamento para 224x224 (interpolação compatível com a entrada da MobileNet).
3.  Normalização baseada no ImageNet.

Essa técnica de engenharia de dados garantiu a consistência das predições em ambiente de produção.

---

## 📦 Como Instalar e Rodar

## 📦 Como Instalar e Rodar

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/BCZero/cifar-10-visao-computacional-10classes.git](https://github.com/BCZero/cifar-10-visao-computacional-10classes.git)
   cd cifar-10-visao-computacional-10classes
   
Crie e ative o ambiente virtual:

Bash

python -m venv venv-gen-ai
.\venv-gen-ai\Scripts\activate
Instale as dependências:

Bash

pip install -r requirements.txt
Inicie o servidor:

Bash

uvicorn main:app --reload
Acesse a documentação interativa:
Abra o navegador em http://127.0.0.1:8000/docs para testar o endpoint /predict.

📂 Estrutura do Projeto
main.py: Ponto de entrada da API e lógica de inferência.

models/: Contém os pesos do modelo treinado (.pth).

requirements.txt: Dependências exatas para reprodução do ambiente.

Desenvolvido como parte dos estudos em Inteligência Artificial e Machine Learning.