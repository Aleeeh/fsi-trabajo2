"""Transfer learning con ResNet18: extractor, fine-tuning parcial y variantes con aumento."""
import argparse
import csv
import json
from pathlib import Path
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from modelo import crear_resnet18, device, eval_tf_resnet, train_tf_resnet
from train import PATIENCE, SEED, fit, run_epoch

ROOT = Path(__file__).resolve().parent
LR_FC = 1e-3
LR_LAYER4 = 1e-4
# nombre, modo ("extractor" | "parcial"), aumento, experimento del que parte
EXPERIMENTS = (
    ("T1_extractor", "extractor", False, None),
    ("T2_finetuning_layer4", "parcial", False, "T1_extractor"),
    ("T3_extractor_aumento", "extractor", True, None),
    ("T3b_finetuning_aumento", "parcial", True, "T3_extractor_aumento"),
)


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


def configurar(model, modo):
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
                          "lr": LR_LAYER4})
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
    ejes[1].set_title("Precisión")
    ejes[1].set_ylabel("Precisión (accuracy)")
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


def predecir(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(dim=1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    parser = argparse.ArgumentParser(description="Transfer learning con ResNet18.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "transfer")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "informe" / "transfer")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla de entrenamiento.")
    parser.add_argument("--experiments", nargs="+", choices=[e[0] for e in EXPERIMENTS])
    parser.add_argument("--no-test", action="store_true", help="No evalúa en test (pruebas).")
    args = parser.parse_args()
    experiments = [e for e in EXPERIMENTS if args.experiments is None or e[0] in args.experiments]
    print("Usando:", device)
    torch.set_num_threads(4)

    plain_train = datasets.ImageFolder(args.data_dir / "train", transform=eval_tf_resnet)
    aug_train = datasets.ImageFolder(args.data_dir / "train", transform=train_tf_resnet)
    val_set = datasets.ImageFolder(args.data_dir / "val", transform=eval_tf_resnet)
    clases = plain_train.classes
    opts = dict(batch_size=args.batch_size, num_workers=args.workers,
                persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, **opts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    resultados, pesos = [], {}
    for name, modo, aumento, parte_de in experiments:
        run_dir = args.report_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed)
        base = crear_resnet18(len(clases))
        model = Resnet(base, modo == "extractor").to(device)
        origen = args.output_dir / f"{parte_de}.pth" if parte_de else None
        if origen is not None:
            if not origen.exists():
                parser.error(f"{name} parte de {parte_de}: falta {origen}")
            model.load_state_dict(torch.load(origen, map_location=device))
        optimizer = configurar(model, modo)
        entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"== {name}: modo={modo}, aumento={'sí' if aumento else 'no'}, "
              f"parte de={parte_de}, parámetros entrenables={entrenables}", flush=True)
        train_loader = DataLoader(
            aug_train if aumento else plain_train, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), **opts)

        t0 = time()
        history = fit(model, train_loader, val_loader, optimizer, args.epochs, PATIENCE)
        segundos = time() - t0

        with open(run_dir / "history.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", *history])
            w.writerows([i + 1, *v] for i, v in enumerate(zip(*history.values())))
        guardar_curvas(history, f"Curvas de entrenamiento: {name}", run_dir / "curvas.png")
        mejor = max(range(len(history["val_accuracy"])), key=history["val_accuracy"].__getitem__)
        y, p = predecir(model, val_loader)
        guardar_matriz(y, p, clases, f"Matriz de confusión (validación): {name}",
                       run_dir / "matriz_confusion.png")
        metricas = {
            "experimento": name, "modo": modo, "aumento": aumento, "parte_de": parte_de,
            "epocas_ejecutadas": len(history["loss"]),
            "mejor_epoca": mejor + 1,
            "train_accuracy": history["accuracy"][mejor],
            "val_accuracy": history["val_accuracy"][mejor],
            "val_loss": history["val_loss"][mejor],
            "tiempo_segundos": round(segundos, 1),
            "parametros_entrenables": entrenables,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metricas, indent=2) + "\n", encoding="utf-8")
        torch.save(model.state_dict(), args.output_dir / f"{name}.pth")
        resultados.append(metricas)

    if args.experiments is None:
        with open(args.report_dir / "resumen.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(resultados[0]))
            w.writeheader()
            w.writerows(resultados)

    # Selección por validación y evaluación única en test.
    if args.no_test or args.experiments is not None:
        return
    elegido = max(resultados, key=lambda r: r["val_accuracy"])
    print(f"Modelo elegido por validación: {elegido['experimento']}", flush=True)
    model = Resnet(crear_resnet18(len(clases)), False).to(device)
    model.load_state_dict(torch.load(args.output_dir / f"{elegido['experimento']}.pth",
                                     map_location=device))
    test_set = datasets.ImageFolder(args.data_dir / "test", transform=eval_tf_resnet)
    y, p = predecir(model, DataLoader(test_set, **opts))
    acc = float((y == p).mean())
    guardar_matriz(y, p, clases, f"Matriz de confusión (test): {elegido['experimento']}",
                   args.report_dir / "mejor_test_matriz.png")
    (args.report_dir / "mejor_test_report.txt").write_text(
        classification_report(y, p, target_names=clases, digits=4), encoding="utf-8")
    (args.report_dir / "mejor_test.json").write_text(json.dumps(
        {"experimento": elegido["experimento"], "test_accuracy": acc, "imagenes_test": len(y)},
        indent=2) + "\n", encoding="utf-8")
    print(f"Acierto en test ({elegido['experimento']}): {acc:.4f}")


if __name__ == "__main__":
    main()
