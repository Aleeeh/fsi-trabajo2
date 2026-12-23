"""Piezas comunes a train.py, evaluate.py y predict.py."""
from dataclasses import dataclass, replace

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


def crear_resnet18(class_count, dropout=0.0, pretrained=True):
    modelo = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    # Sustituimos la última capa (1000 clases de ImageNet) por la nuestra.
    modelo.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, class_count)) \
        if dropout > 0 else nn.Linear(512, class_count)
    return modelo

# Una sola definición de cada arquitectura para entrenar y recargar sin red.
@dataclass(frozen=True)
class Config:
    family: str = "cnn"
    filters: tuple = (32, 64, 128)
    dropout: float = 0.4
    aug: bool = False
    lr: float = 0.001
    wd: float = 0.0
    bn: bool = False
    layer4_lr: float = 1e-4
    plateau: bool = False
    smoothing: float = 0.0
    crop: bool = False
    erase: bool = False


BASE = Config()
DEEP = Config(filters=(64, 128, 256, 256), dropout=0.2)
MODELS = {
    "base": BASE,
    "referencia": replace(BASE, dropout=0.25),
    "aumento": replace(BASE, dropout=0.25, aug=True),
    "adam_0003": replace(BASE, dropout=0.25, lr=0.0003),
    "dropout_04": BASE,
    "e_do02": DEEP,
    "wd4": replace(DEEP, wd=1e-4),
    "wd3": replace(DEEP, wd=1e-3),
    "e_aug": replace(DEEP, aug=True),
    "e_aug_wd": replace(DEEP, aug=True, wd=1e-3),
    "e_aug_bn": replace(DEEP, aug=True, bn=True),
    "e_crop": replace(DEEP, aug=True, crop=True),
    "e_erase": replace(DEEP, aug=True, erase=True),
    "e_bn": replace(DEEP, bn=True),
    "t1": Config("extractor", dropout=0),
    "t2": Config("partial", dropout=0),
    "t3": Config("extractor", dropout=0, aug=True),
    "t3b": Config("partial", dropout=0, aug=True),
    "t4": Config("partial", dropout=0, aug=True, layer4_lr=3e-5),
    "t5": Config("partial", dropout=0, aug=True, plateau=True),
    "t_smooth": Config("partial", dropout=0, aug=True, smoothing=0.05),
    "hybrid": Config("hybrid", DEEP.filters, DEEP.dropout),
}
MODELS["t6"] = replace(MODELS["t5"], aug=False)
MODELS["t7"] = replace(MODELS["t5"], smoothing=0.05)


class Hybrid(nn.Module):
    """Una vista RGB común. La rama congelada recibe normalización ImageNet."""

    def __init__(self, config, n, pretrained):
        super().__init__()
        self.base = crear_resnet18(n, pretrained=pretrained)
        self.base.fc = nn.Identity()
        self.base.requires_grad_(False)
        self.cnn = crear_modelo_v2(n, filtros=config.filters)[:-2]
        self.head = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(512 + config.filters[-1], n))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x):
        features = self.base((x - self.mean) / self.std)
        small = nn.functional.interpolate(x, size=IMAGE_SIZE, mode="bilinear",
                                          align_corners=False, antialias=True)
        return self.head(torch.cat([features, self.cnn(small)], dim=1))


def transform(config, training=False):
    aug = config.aug and training
    if config.family == "cnn":
        if aug and (config.crop or config.erase):
            ops = list(train_transform.transforms)
            if config.crop:
                ops[0] = v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0))
            if config.erase:
                ops.append(v2.RandomErasing(p=0.25, scale=(0.02, 0.12)))
            return v2.Compose(ops)
        return train_transform if aug else validation_transform
    if config.family == "hybrid":
        return v2.Compose([v2.Resize(RESNET_SIZE), v2.ToImage(),
                           v2.ToDtype(torch.float32, scale=True)])
    return train_tf_resnet if aug else eval_tf_resnet


def build(config, n, pretrained=False):
    if config.family == "cnn":
        return crear_modelo_v2(n, config.dropout, config.bn, config.filters)
    if config.family == "hybrid":
        return Hybrid(config, n, pretrained)
    from transfer import Resnet
    return Resnet(crear_resnet18(n, pretrained=pretrained), config.family == "extractor")


def restore(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = Config(**checkpoint["config"])
    model = build(config, len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), transform(config), checkpoint
