"""Batería de técnicas opcionales: cada una se compara con una referencia, con varias semillas.

Cada experimento cambia UN solo factor respecto a la configuración base de su familia:
  - familia "cnn":    CNN propia (la mejor del paso 2, E_do02).
  - familia "resnet": ResNet18 preentrenada con fine-tuning de layer4 (como T2).
  - familia "arq":    otras arquitecturas preentrenadas con el mismo esquema que la ResNet18.
La selección de cada ejecución es por validación (early stopping); el test solo se informa.
Es reanudable: si una ejecución ya tiene metrics.json, se salta.

Ejemplos:
  python tecnicas.py --grupo cnn --semillas 1337          # cribado rápido, una semilla
  python tecnicas.py --grupo todo --semillas 1337 1338 1339
"""
import argparse
import copy
import csv
import json
from pathlib import Path
from time import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import get_model
from torchvision.transforms import v2

from modelo import IMAGENET_MEAN, IMAGENET_STD, crear_modelo_v2, device
from transfer import guardar_curvas

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------------
# Configuración base de cada familia y lista de experimentos
# --------------------------------------------------------------------------------------------
BASE_CNN = dict(familia="cnn", arch="cnn", filtros=(64, 128, 256, 256), bn=False, dropout=0.2,
                tam=150, modo="", aug="none", mix="none", ls=0.0, wd=0.0, opt="adam",
                sched="none", lr=1e-3, lr_bb=None, epocas=100, paciencia=10)
BASE_TL = dict(familia="resnet", arch="resnet18", filtros=None, bn=False, dropout=0.0, tam=224,
               modo="l4", aug="none", mix="none", ls=0.0, wd=0.0, opt="adam", sched="none",
               lr=1e-3, lr_bb=1e-4, epocas=30, paciencia=10)


def _e(base, vs, nombre, motivo, **cambios):
    return dict(nombre=nombre, vs=vs, motivo=motivo, cfg={**base, **cambios})


C, R = BASE_CNN, BASE_TL
EXPERIMENTOS = [
    # ---------------- CNN propia: regularización, aumento, optimización ----------------
    _e(C, None, "C0_base", "Referencia: mejor CNN propia del paso 2 (E_do02). Todo se compara con ella."),
    _e(C, "C0_base", "C_wd1e-4", "Weight decay (L2) 1e-4 en Adam: penaliza pesos grandes para frenar "
       "el sobreajuste (train 92 % vs val 82 %).", wd=1e-4),
    _e(C, "C0_base", "C_wd1e-3", "Weight decay 1e-3: misma idea con regularización diez veces más fuerte.",
       wd=1e-3),
    _e(C, "C0_base", "C_adamw", "AdamW (weight decay desacoplado, 1e-2): la forma recomendada de aplicar "
       "weight decay con Adam.", opt="adamw", wd=1e-2),
    _e(C, "C0_base", "C_ls", "Label smoothing 0,1: objetivos suaves para que la red no se vuelva "
       "excesivamente segura en el entrenamiento.", ls=0.1),
    _e(C, "C0_base", "C_aug_basica", "Aumento básico (volteo, giro, zoom, brillo): ya probado una vez en "
       "el paso 2 (descartado); aquí se repite con 3 semillas.", aug="basica"),
    _e(C, "C0_base", "C_aug_fuerte", "Aumento fuerte (RandomResizedCrop, giros mayores, ColorJitter "
       "completo, RandomErasing): ataca directamente la brecha train-val.", aug="fuerte"),
    _e(C, "C0_base", "C_mixup", "Mixup: mezcla pares de fotos y sus etiquetas; regularizador que "
       "suele ayudar con pocos datos.", mix="mixup"),
    _e(C, "C0_base", "C_cutmix", "CutMix: pega un recorte de otra foto y mezcla las etiquetas "
       "en proporción al área.", mix="cutmix"),
    _e(C, "C0_base", "C_plateau", "ReduceLROnPlateau (×0,5 tras 4 épocas sin mejorar val_loss): "
       "baja el lr cuando se estanca.", sched="plateau"),
    _e(C, "C0_base", "C_cosine", "Cosine annealing a 60 épocas (sin parada temprana): lr decreciente "
       "suave hasta casi 0.", sched="cosine", epocas=60, paciencia=60),
    _e(C, "C0_base", "C_sgd", "SGD con momento 0,9 y Nesterov (lr 0,02) en lugar de Adam: a veces "
       "generaliza mejor.", opt="sgd", lr=2e-2),
    _e(C, "C0_base", "C_bn", "BatchNorm sobre la base nueva: en el paso 2 se descartó con la base antigua "
       "(dropout 0,4, 3 bloques).", bn=True),
    _e(C, "C0_base", "C_bn_lr3e-3", "BatchNorm permite lr mayores: se prueba lr 3e-3 con BN.",
       bn=True, lr=3e-3),
    _e(C, "C0_base", "C_res224", "Más resolución de entrada (224 en vez de 150): más detalle de "
       "pétalos y hojas.", tam=224),
    _e(C, "C0_base", "C_combo1", "Combinación de lo regularizador: aumento fuerte + label smoothing + "
       "AdamW + cosine (100 épocas).", aug="fuerte", ls=0.1, opt="adamw", wd=1e-2,
       sched="cosine", epocas=100, paciencia=100),
    _e(C, "C0_base", "C_combo2", "C_combo1 + BatchNorm + CutMix: el máximo de técnicas juntas.",
       aug="fuerte", ls=0.1, opt="adamw", wd=1e-2, sched="cosine", epocas=100, paciencia=100,
       bn=True, mix="cutmix"),
    # ---------------- ResNet18: cuánto descongelar, regularización, aumento ----------------
    _e(R, "R0_base", "R_fc", "Solo se entrena la capa final (extractor de características, como T1).",
       modo="fc"),
    _e(R, None, "R0_base", "Referencia: ResNet18 con fine-tuning de layer4 desde ImageNet (como T2, "
       "pero sin la fase previa de extractor, para que el esquema sea igual en todas las pruebas)."),
    _e(R, "R0_base", "R_l34", "Descongelar también layer3 (más capacidad de adaptación).", modo="l34"),
    _e(R, "R0_base", "R_todo", "Fine-tuning de toda la red con lr 1e-4 en el backbone.", modo="todo"),
    _e(R, "R0_base", "R_lrbb3e-4", "lr del backbone 3e-4 (más agresivo).", lr_bb=3e-4),
    _e(R, "R0_base", "R_lrbb3e-5", "lr del backbone 3e-5 (más conservador).", lr_bb=3e-5),
    _e(R, "R0_base", "R_drop03", "Dropout 0,3 antes de la capa final.", dropout=0.3),
    _e(R, "R0_base", "R_wd", "Weight decay 1e-4 en Adam.", wd=1e-4),
    _e(R, "R0_base", "R_adamw", "AdamW con weight decay 1e-2.", opt="adamw", wd=1e-2),
    _e(R, "R0_base", "R_ls", "Label smoothing 0,1.", ls=0.1),
    _e(R, "R0_base", "R_aug_basica", "Aumento básico (T3b lo mostró sin mejora con 3 semillas).",
       aug="basica"),
    _e(R, "R0_base", "R_aug_fuerte", "Aumento fuerte (RandomResizedCrop, ColorJitter, RandomErasing).",
       aug="fuerte"),
    _e(R, "R0_base", "R_mixup", "Mixup.", mix="mixup"),
    _e(R, "R0_base", "R_cutmix", "CutMix.", mix="cutmix"),
    _e(R, "R0_base", "R_cosine", "Cosine annealing a 20 épocas, sin parada temprana.",
       sched="cosine", epocas=20, paciencia=20),
    _e(R, "R0_base", "R_plateau", "ReduceLROnPlateau.", sched="plateau"),
    _e(R, "R0_base", "R_sgd", "SGD con momento (lr 1e-2 en la cabeza, 1e-3 en el backbone).",
       opt="sgd", lr=1e-2, lr_bb=1e-3),
    _e(R, "R0_base", "R_tam160", "Entrada a 160 en vez de 224: coste menor, ¿pierde precisión?", tam=160),
    _e(R, "R0_base", "R_combo", "Combinación: layer3+4, aumento fuerte, label smoothing, AdamW, "
       "cosine (30 épocas).", modo="l34", aug="fuerte", ls=0.1, opt="adamw", wd=1e-2,
       sched="cosine", epocas=30, paciencia=30),
    # ---------------- Otras arquitecturas preentrenadas (mismo esquema que R0_base) ----------------
    _e(R, "R0_base", "A_resnet50", "ResNet50: la hermana mayor (23 M parámetros).", familia="arq", arch="resnet50"),
    _e(R, "R0_base", "A_efficientnet_b0", "EfficientNet-B0: arquitectura moderna y eficiente.",
       familia="arq", arch="efficientnet_b0"),
    _e(R, "R0_base", "A_mobilenet_v3", "MobileNetV3-Large: red ligera pensada para móviles.",
       familia="arq", arch="mobilenet_v3_large"),
    _e(R, "R0_base", "A_convnext_tiny", "ConvNeXt-Tiny: CNN moderna con diseño tipo transformer.",
       familia="arq", arch="convnext_tiny"),
]

# Cabeza y últimas etapas de cada arquitectura (para decidir qué se descongela).
ARQ = {
    "resnet18": dict(cabeza="fc", l4=["layer4"], l34=["layer3", "layer4"]),
    "resnet50": dict(cabeza="fc", l4=["layer4"], l34=["layer3", "layer4"]),
    "efficientnet_b0": dict(cabeza="classifier", l4=["features.7", "features.8"]),
    "mobilenet_v3_large": dict(cabeza="classifier", l4=["features.15", "features.16"]),
    "convnext_tiny": dict(cabeza="classifier", l4=["features.7"]),
}


# --------------------------------------------------------------------------------------------
# Transformaciones
# --------------------------------------------------------------------------------------------
def transformaciones(cfg):
    """Devuelve (transformación de entrenamiento, transformación de evaluación)."""
    tam = (cfg["tam"], cfg["tam"])
    final = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    if cfg["arch"] != "cnn":  # los modelos preentrenados esperan la normalización de ImageNet
        final.append(v2.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    evaluacion = v2.Compose([v2.Resize(tam), *final])
    if cfg["aug"] == "basica":  # el mismo aumento que train_transform del cuaderno de clase
        entrenamiento = v2.Compose([
            v2.Resize(tam), v2.RandomHorizontalFlip(), v2.RandomRotation(15),
            v2.RandomAffine(degrees=0, scale=(0.9, 1.1)),
            v2.ColorJitter(brightness=0.1, contrast=0.1), *final])
    elif cfg["aug"] == "fuerte":
        entrenamiento = v2.Compose([
            v2.RandomResizedCrop(tam, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            v2.RandomHorizontalFlip(), v2.RandomRotation(25),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            *final, v2.RandomErasing(p=0.25, scale=(0.02, 0.15))])
    else:
        entrenamiento = evaluacion
    return entrenamiento, evaluacion


# --------------------------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------------------------
def crear_modelo_cfg(cfg, n_clases):
    """Devuelve (modelo, grupos de parámetros entrenables [cabeza, backbone])."""
    if cfg["arch"] == "cnn":
        modelo = crear_modelo_v2(n_clases, cfg["dropout"], cfg["bn"], tuple(cfg["filtros"]))
        return modelo, [dict(params=list(modelo.parameters()), lr=cfg["lr"])]
    info = ARQ[cfg["arch"]]
    modelo = get_model(cfg["arch"], weights="DEFAULT")
    if info["cabeza"] == "fc":
        modelo.fc = (nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(modelo.fc.in_features, n_clases))
                     if cfg["dropout"] > 0 else nn.Linear(modelo.fc.in_features, n_clases))
        cabeza = modelo.fc
    else:  # classifier: se cambia la última Linear y se entrena todo el clasificador
        ultima = modelo.classifier[-1]
        modelo.classifier[-1] = nn.Linear(ultima.in_features, n_clases)
        cabeza = modelo.classifier
    for p in modelo.parameters():
        p.requires_grad = False
    ids_cabeza = {id(p) for p in cabeza.parameters()}
    for p in cabeza.parameters():
        p.requires_grad = True
    backbone = []
    if cfg["modo"] != "fc":
        prefijos = info[cfg["modo"]] if cfg["modo"] in info else None
        for nombre, p in modelo.named_parameters():
            if id(p) in ids_cabeza:
                continue
            if cfg["modo"] == "todo" or any(nombre.startswith(pref + ".") for pref in prefijos):
                p.requires_grad = True
                backbone.append(p)
    grupos = [dict(params=list(cabeza.parameters()), lr=cfg["lr"])]
    if backbone:
        grupos.append(dict(params=backbone, lr=cfg["lr_bb"]))
    return modelo, grupos


def fijar_bn(modelo):
    """BatchNorm sin parámetros entrenables se queda en modo evaluación (estadísticas de ImageNet)."""
    for m in modelo.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(
                p.requires_grad for p in m.parameters(recurse=False)):
            m.eval()


def crear_optimizador(cfg, grupos):
    if cfg["opt"] == "adam":
        return torch.optim.Adam(grupos, weight_decay=cfg["wd"])
    if cfg["opt"] == "adamw":
        return torch.optim.AdamW(grupos, weight_decay=cfg["wd"])
    return torch.optim.SGD(grupos, momentum=0.9, nesterov=True, weight_decay=cfg["wd"])


# --------------------------------------------------------------------------------------------
# Entrenamiento y evaluación
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluar(modelo, loader, tta=False):
    """Devuelve (pérdida, exactitud, probabilidades, etiquetas). Con tta promedia la foto y su espejo."""
    modelo.eval()
    perdidas, probs, etiquetas = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = modelo(x)
        perdidas += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        p = logits.softmax(1)
        if tta:
            p = (p + modelo(torch.flip(x, dims=[3])).softmax(1)) / 2
        probs.append(p.cpu())
        etiquetas.append(y.cpu())
    probs, etiquetas = torch.cat(probs), torch.cat(etiquetas)
    return perdidas / len(etiquetas), (probs.argmax(1) == etiquetas).float().mean().item(), \
        probs.numpy(), etiquetas.numpy()


def ajustar(modelo, optimizador, cfg, train_loader, val_loader, n_clases):
    ls = cfg["ls"]
    perdida = nn.CrossEntropyLoss(label_smoothing=ls)
    mezcla = {"none": None,
              "mixup": v2.MixUp(num_classes=n_clases),
              "cutmix": v2.CutMix(num_classes=n_clases)}[cfg["mix"]]
    if cfg["sched"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=cfg["epocas"])
    elif cfg["sched"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, factor=0.5, patience=4)
    else:
        sched = None
    historia = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    mejor, mejores_pesos, espera = -1.0, None, 0
    for epoca in range(cfg["epocas"]):
        t0 = time()
        modelo.train()
        fijar_bn(modelo)
        total, aciertos, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if mezcla is not None:
                x, y = mezcla(x, y)  # y pasa a ser una distribución de probabilidad (n_clases)
            pred = modelo(x)
            loss = perdida(pred, y)
            optimizador.zero_grad()
            loss.backward()
            optimizador.step()
            duro = y.argmax(1) if y.ndim == 2 else y  # con mezcla, la clase dominante
            total += loss.item() * len(x)
            aciertos += (pred.argmax(1) == duro).sum().item()
            n += len(x)
        val_loss, val_acc, _, _ = evaluar(modelo, val_loader)
        if sched is not None:
            sched.step(val_loss) if cfg["sched"] == "plateau" else sched.step()
        for k, v in zip(historia, (total / n, aciertos / n, val_loss, val_acc)):
            historia[k].append(v)
        print(f"  Época {epoca + 1:3d} - {time() - t0:.0f}s - loss {total / n:.4f} - acc {aciertos / n:.4f}"
              f" - val_loss {val_loss:.4f} - val_acc {val_acc:.4f}", flush=True)
        if val_acc > mejor:
            mejor, mejores_pesos, espera = val_acc, copy.deepcopy(modelo.state_dict()), 0
        else:
            espera += 1
            if espera >= cfg["paciencia"]:
                print(f"  Early stopping ({cfg['paciencia']} épocas sin mejorar). Mejor val {mejor:.4f}")
                break
    modelo.load_state_dict(mejores_pesos)
    return historia


def ejecutar(exp, semilla, datos, args):
    cfg = exp["cfg"]
    carpeta = args.informe / cfg["familia"] / f"{exp['nombre']}_s{semilla}"
    if (carpeta / "metrics.json").exists():
        print(f"== {exp['nombre']} semilla {semilla}: ya hecho, se salta", flush=True)
        return
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"== {exp['nombre']} semilla {semilla}: {exp['motivo']}", flush=True)
    tf_train, tf_eval = transformaciones(cfg)
    train = datasets.ImageFolder(datos / "train", transform=tf_train)
    val = datasets.ImageFolder(datos / "val", transform=tf_eval)
    test = datasets.ImageFolder(datos / "test", transform=tf_eval)
    opts = dict(batch_size=args.batch_size, num_workers=args.workers,
                persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(semilla),
                              **opts)
    val_loader, test_loader = DataLoader(val, **opts), DataLoader(test, **opts)
    torch.manual_seed(semilla)
    modelo, grupos = crear_modelo_cfg(cfg, len(train.classes))
    modelo.to(device)
    optimizador = crear_optimizador(cfg, grupos)
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    t0 = time()
    historia = ajustar(modelo, optimizador, cfg, train_loader, val_loader, len(train.classes))
    segundos = time() - t0
    with open(carpeta / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", *historia])
        w.writerows([i + 1, *v] for i, v in enumerate(zip(*historia.values())))
    guardar_curvas(historia, f"{exp['nombre']} (semilla {semilla})", carpeta / "curvas.png")
    e = max(range(len(historia["val_accuracy"])), key=historia["val_accuracy"].__getitem__)
    _, val_acc, val_p, val_y = evaluar(modelo, val_loader)
    _, val_tta, val_p_tta, _ = evaluar(modelo, val_loader, tta=True)
    _, test_acc, test_p, test_y = evaluar(modelo, test_loader)
    _, test_tta, test_p_tta, _ = evaluar(modelo, test_loader, tta=True)
    np.savez_compressed(carpeta / "probs.npz", val=val_p, val_tta=val_p_tta, val_y=val_y,
                        test=test_p, test_tta=test_p_tta, test_y=test_y)
    metricas = {
        "nombre": exp["nombre"], "vs": exp["vs"], "semilla": semilla, "motivo": exp["motivo"],
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "dispositivo": str(device), "epocas_ejecutadas": len(historia["loss"]),
        "mejor_epoca": e + 1, "train_accuracy": historia["accuracy"][e],
        "val_accuracy": val_acc, "val_accuracy_tta": val_tta,
        "test_accuracy": test_acc, "test_accuracy_tta": test_tta,  # solo se informan
        "tiempo_segundos": round(segundos, 1), "parametros_entrenables": entrenables,
    }
    (carpeta / "metrics.json").write_text(json.dumps(metricas, indent=2) + "\n", encoding="utf-8")
    print(f"   -> val {val_acc:.4f} (TTA {val_tta:.4f}) | test {test_acc:.4f} (TTA {test_tta:.4f}) "
          f"| {segundos:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Batería de técnicas opcionales con varias semillas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--informe", type=Path, default=ROOT / "informe" / "tecnicas")
    parser.add_argument("--grupo", choices=["cnn", "resnet", "arq", "todo"], default="todo")
    parser.add_argument("--solo", nargs="+", help="Nombres concretos de experimentos.")
    parser.add_argument("--semillas", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--permitir-cpu", action="store_true", help="Solo para pruebas de humo.")
    parser.add_argument("--epocas-max", type=int, help="Recorta las épocas (solo pruebas de humo).")
    args = parser.parse_args()
    print("Usando:", device, flush=True)
    if device.type != "cuda" and not args.permitir_cpu:
        raise SystemExit("CUDA no disponible: paro para no entrenar en CPU.")
    lista = [x for x in EXPERIMENTOS
             if (args.grupo == "todo" or x["cfg"]["familia"] == args.grupo)
             and (args.solo is None or x["nombre"] in args.solo)]
    if args.epocas_max:
        for x in lista:
            x["cfg"] = {**x["cfg"], "epocas": min(x["cfg"]["epocas"], args.epocas_max)}
    t0 = time()
    for x in lista:
        for semilla in args.semillas:
            ejecutar(x, semilla, args.data_dir, args)
    print(f"\nTiempo total: {time() - t0:.0f} s. Resultados en {args.informe}", flush=True)


if __name__ == "__main__":
    main()
