"""Piezas comunes a train.py, evaluate.py y predict.py."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

IMAGE_SIZE = (150, 150)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# Solo se redimensiona y se pasa a tensor con valores entre 0 y 1.
# Se usa para validación, prueba y predicción.
validation_transform = v2.Compose([
    v2.Resize(IMAGE_SIZE),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])

# Data augmentation: transformaciones aleatorias que solo se aplican al
# conjunto de entrenamiento, como en el cuaderno de clase.
train_transform = v2.Compose([
    v2.Resize(IMAGE_SIZE),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(15),                          # Giros de hasta 15 grados
    v2.RandomAffine(degrees=0, scale=(0.9, 1.1)),   # Zoom de un ±10 %
    v2.ColorJitter(brightness=0.1, contrast=0.1),   # Brillo y contraste
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


def crear_modelo(class_count, dropout=0.25):
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3),    # 3x150x150  -> 32x148x148
        nn.ReLU(),
        nn.MaxPool2d(2),                    # -> 32x74x74
        nn.Conv2d(32, 64, kernel_size=3),   # -> 64x72x72
        nn.ReLU(),
        nn.MaxPool2d(2),                    # -> 64x36x36
        nn.Conv2d(64, 128, kernel_size=3),  # -> 128x34x34
        nn.ReLU(),
        nn.MaxPool2d(2),                    # -> 128x17x17
        nn.AdaptiveAvgPool2d(1),            # Global Average Pooling -> 128x1x1
        nn.Flatten(),                       # -> 128
        nn.Dropout(dropout),
        nn.Linear(128, class_count),        # Sin softmax: la aplica CrossEntropyLoss
    )


def crear_modelo_v2(class_count, dropout=0.4, bn=False, filtros=(32, 64, 128)):
    """CNN configurable: un bloque Conv(3x3)[+BatchNorm]+ReLU+MaxPool por cada valor de `filtros`."""
    capas, entrada = [], 3
    for salida in filtros:
        capas.append(nn.Conv2d(entrada, salida, kernel_size=3))
        if bn:
            capas.append(nn.BatchNorm2d(salida))
        capas += [nn.ReLU(), nn.MaxPool2d(2)]
        entrada = salida
    return nn.Sequential(*capas, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(dropout), nn.Linear(entrada, class_count))


# --- Transfer learning con ResNet18 preentrenada en ImageNet ---------------
RESNET_SIZE = (224, 224)
_resnet_pesos = ResNet18_Weights.DEFAULT.transforms()
IMAGENET_MEAN = list(_resnet_pesos.mean)
IMAGENET_STD = list(_resnet_pesos.std)

# Mismo aumento que train_transform, pero a 224 y con la normalización de ImageNet.
train_tf_resnet = v2.Compose([
    v2.Resize(RESNET_SIZE),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(15),
    v2.RandomAffine(degrees=0, scale=(0.9, 1.1)),
    v2.ColorJitter(brightness=0.1, contrast=0.1),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Validación, prueba y entrenamiento sin aumento.
eval_tf_resnet = v2.Compose([
    v2.Resize(RESNET_SIZE),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def crear_resnet18(class_count, dropout=0.0):
    modelo = resnet18(weights=ResNet18_Weights.DEFAULT)
    # Sustituimos la última capa (1000 clases de ImageNet) por la nuestra.
    modelo.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, class_count)) \
        if dropout > 0 else nn.Linear(512, class_count)
    return modelo
