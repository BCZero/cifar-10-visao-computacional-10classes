# main.py
import io
import os  # Biblioteca essencial para manipulação de caminhos
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException

# 1. Configuração de Caminhos Dinâmicos
# Descobre o caminho da pasta onde este arquivo main.py está localizado
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Constrói o caminho para o arquivo .pth dentro da subpasta /models
CAMINHO_PESOS = os.path.join(BASE_DIR, "models", "mobilenet_weights_ep8_acc0909.pth")

class MobileNetV3Finetune(nn.Module):
    def __init__(self, class_labels):
        super(MobileNetV3Finetune, self).__init__()
        self.num_classes = len(class_labels)
        self.class_labels = class_labels
        
        self._model = timm.create_model(
            'mobilenetv3_small_100', 
            pretrained=True, 
            num_classes=self.num_classes
        )
        self.transform = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        return self._model(x)

    def configure_preprocessing(self):
        """
        Configuração com 'Filtro de Miopia' para compatibilidade com o CIFAR-10.
        Reduz para 32x32 para simular o treino e expande para 224x224 para a rede.
        """
        input_size = 224
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),                 
            transforms.Resize((input_size, input_size)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _preprocess_pil_list(self, pil_images):
        if self.transform is None:
            raise ValueError("O pré-processamento não foi configurado.")
        batch_tensor = torch.stack([self.transform(img) for img in pil_images])
        return batch_tensor.to(self.device)

    def predict_batch(self, pil_images):
        if not pil_images:
            return []
        self.eval()
        input_batch = self._preprocess_pil_list(pil_images)
        with torch.no_grad():
            outputs = self(input_batch)
            _, preds = torch.max(outputs, 1)
        probs = F.softmax(outputs, dim=1)
        results = []
        for idx_img, p in enumerate(preds):
            idx_classe = p.item()
            results.append({
                'class_id': idx_classe,
                'label': self.class_labels[idx_classe],
                'probs': probs[idx_img].tolist(), 
            })
        return results

    def load_model(self, model_path):
        try:
            # Verifica se o arquivo realmente existe antes de tentar carregar
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Arquivo de pesos não encontrado em: {model_path}")
                
            checkpoint = torch.load(model_path, map_location=self.device)
            self.load_state_dict(checkpoint)
            print(f"Sucesso: Pesos carregados de {model_path}")
        except Exception as e:
            print(f"Erro Crítico ao carregar pesos: {e}")

# 2. Inicialização da API
app = FastAPI(title="API Classificadora CIFAR-10 - Estudo ADS")

classes_br = ['aviao', 'carro', 'ave', 'gato', 'cervo', 
              'cachorro', 'sapo', 'cavalo', 'navio', 'caminhao']

modelo_cv = MobileNetV3Finetune(classes_br)
modelo_cv.configure_preprocessing()
modelo_cv.load_model(CAMINHO_PESOS)

@app.post("/predict")
async def predizer_imagem(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="O arquivo enviado deve ser uma imagem.")
    
    try:
        conteudo = await file.read()
        imagem = Image.open(io.BytesIO(conteudo)).convert("RGB")
        resultado = modelo_cv.predict_batch([imagem])
        
        return {
            "status": "sucesso",
            "metadata": {
                "arquivo": file.filename,
                "resolucao_processamento": "32x32 (upscaled to 224x224)"
            },
            "predicao": resultado[0]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro interno no processamento: {str(e)}")