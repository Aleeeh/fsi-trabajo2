"""Ajuste de ResNet18 y gráficos comunes a todos los experimentos."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

LR_FC = 1e-3
LR_LAYER4 = 1e-4


def set_batchnorm_eval(model):
    # Las BatchNorm del backbone se quedan en modo evaluación (estadísticas de ImageNet)
    # y sus parámetros congelados, también cuando se descongela layer4.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False


class Resnet(nn.Module):
    """Envuelve la ResNet para mantener BN en eval aunque se llame a train()."""

    def __init__(self, base, frozen_backbone):
        super().__init__()
        self.base = base
        self.frozen_backbone = frozen_backbone  # True: backbone completo sin gradiente

    def train(self, mode=True):
        super().train(mode)
        set_batchnorm_eval(self.base)
        if mode and self.frozen_backbone:
            # Backbone congelado: también sin dropout/estado de entrenamiento
            for name, child in self.base.named_children():
                if name != "fc":
                    child.eval()
        return self

    def forward(self, x):
        b = self.base
        if self.frozen_backbone:
            with torch.no_grad():
                x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
                x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
                x = torch.flatten(b.avgpool(x), 1)
        else:
            with torch.no_grad():
                x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
                x = b.layer3(b.layer2(b.layer1(x)))
            x = torch.flatten(b.avgpool(b.layer4(x)), 1)
        return b.fc(x)


def configurar(model, modo, layer4_lr=LR_LAYER4):
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.base.fc.parameters():
        p.requires_grad = True
    if modo == "parcial":
        for p in model.base.layer4.parameters():
            p.requires_grad = True
    set_batchnorm_eval(model.base)
    model.frozen_backbone = modo == "extractor"
    grupos = [{"params": list(model.base.fc.parameters()), "lr": LR_FC}]
    if modo == "parcial":
        grupos.insert(0, {"params": [p for p in model.base.layer4.parameters() if p.requires_grad],
                          "lr": layer4_lr})
    return torch.optim.Adam(grupos)


def guardar_curvas(history, titulo, destino):
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4))
    epocas = range(1, len(history["loss"]) + 1)
    ejes[0].plot(epocas, history["loss"], label="Entrenamiento")
    ejes[0].plot(epocas, history["val_loss"], label="Validación")
    ejes[0].set_title("Pérdida")
    ejes[0].set_ylabel("Pérdida (entropía cruzada)")
    ejes[1].plot(epocas, history["accuracy"], label="Entrenamiento")
    ejes[1].plot(epocas, history["val_accuracy"], label="Validación")
    ejes[1].set_title("Exactitud")
    ejes[1].set_ylabel("Exactitud (accuracy)")
    for eje in ejes:
        eje.set_xlabel("Época")
        eje.legend()
        eje.grid(alpha=0.3)
    figura.suptitle(titulo)
    figura.tight_layout()
    figura.savefig(destino, dpi=100)
    plt.close(figura)


def guardar_matriz(y_true, y_pred, clases, titulo, destino):
    matriz = confusion_matrix(y_true, y_pred, labels=range(len(clases)))
    norm = matriz / matriz.sum(axis=1, keepdims=True)
    figura, eje = plt.subplots(figsize=(6.5, 5.5))
    imagen = eje.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    figura.colorbar(imagen, label="Proporción por clase real")
    eje.set_xticks(range(len(clases)), clases, rotation=45, ha="right")
    eje.set_yticks(range(len(clases)), clases)
    for i in range(len(clases)):
        for j in range(len(clases)):
            eje.text(j, i, f"{norm[i, j]:.2f}\n({matriz[i, j]})", ha="center", va="center",
                     color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")
    eje.set_title(titulo)
    figura.tight_layout()
    figura.savefig(destino, dpi=100)
    plt.close(figura)


if __name__ == "__main__":
    from train import main
    main(["t1", "t2", "t3", "t3b"])
