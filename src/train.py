"""
Entraîne le CRNN causal avec la CTC : python src/train.py [--preset brazier] [--epochs 30]
- lit clips/<preset>/train.csv, valid.csv et stats.npz (écrits par src/preprocessing/split.py)
- le DataLoader ne fait que np.load + torch.from_numpy (consigne du prof), la standardisation
  est dans le modèle (buffers mean/std, sauvés avec le checkpoint)
- une loss de valid par époque. checkpoints/<run>/last.pt à chaque époque, best.pt quand
  la loss de valid baisse. --resume repart de last.pt
- early stopping : arrêt après --patience époques sans nouvelle meilleure valid (défaut 10,
  soit ~30 passages sur l'audio car les clips se chevauchent). Le compteur survit à --resume
- checkpoints/<run>/history.csv : une ligne par époque (epoch, train_loss, valid_loss, lr,
  seconds) pour tracer les courbes : pd.read_csv(...).plot(x="epoch"). Repart de zéro sans
  --resume, continue avec
- --overfit 10 : les 10 premiers clips du train servent de train et de valid, la loss doit
  tendre vers 0. À faire avant de lancer sur tout DALI
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tqdm
from codecarbon import EmissionsTracker
from torch.utils.data import DataLoader, Dataset

from const import BLANK_ID, CLIPS_DIR, DATA_DIR
from models.crnn import AcousticCRNN


class ClipDataset(Dataset):
    """Clips d'un manifest (train.csv ou valid.csv) : (spectro [n_mels, T] float32, ids int64)."""

    def __init__(self, clip_dir, manifest, limit=None):
        with open(clip_dir / manifest, newline="", encoding="utf-8") as f:
            self.files = [clip_dir / row["file"] for row in csv.DictReader(f)][:limit]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i]) as npz:
            return torch.from_numpy(npz["spectro"].astype(np.float32)), torch.from_numpy(npz["ids"].astype(np.int64))


def collate(batch):
    """Tous les clips ont la même durée : spectros empilées [B, n_mels, T]. Cibles mises bout à
    bout en 1D avec leurs longueurs, un format que CTCLoss accepte directement."""
    spectros, ids = zip(*batch)
    return torch.stack(spectros), torch.cat(ids), torch.tensor([len(i) for i in ids])


def run_epoch(model, loader, ctc, device, optimizer=None, desc=""):
    """Une passe sur loader, avec mise à jour des poids si optimizer est donné. Renvoie la loss moyenne.
    Barre tqdm en clips (pas en batchs) : 52000/117011 clips, temps restant, loss moyenne courante."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    bar = tqdm.tqdm(total=len(loader.dataset), desc=desc, unit="clip", mininterval=1)
    with torch.set_grad_enabled(training):
        for spectro, targets, target_lengths in loader:
            log_probs = model(spectro.to(device)).log_softmax(-1).transpose(0, 1)  # [T, B, C]
            input_lengths = torch.full((spectro.shape[0],), log_probs.shape[0], dtype=torch.long, device=device)
            loss = (ctc(log_probs, targets.to(device), input_lengths, target_lengths) / input_lengths.float()).mean()
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # les LSTM explosent vite en CTC
                optimizer.step()
            total += loss.item() * len(target_lengths)
            n += len(target_lengths)
            bar.update(len(target_lengths))
            bar.set_postfix(loss=f"{total / n:.3f}", refresh=False)
    bar.close()
    return total / n


def main():
    ap = argparse.ArgumentParser(description="Entraînement CTC du CRNN causal sur clips/<preset>/")
    ap.add_argument("--preset", default="brazier", help="dossier de clips/ (brazier, park, ...)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=1024, help="taille du LSTM")
    ap.add_argument("--workers", type=int, default=4, help="processus du DataLoader")
    ap.add_argument("--overfit", type=int, metavar="N", help="sur-apprendre N clips (test de la boucle)")
    ap.add_argument("--resume", action="store_true", help="reprendre de checkpoints/<run>/last.pt")
    ap.add_argument("--run", help="sous-dossier de checkpoints/ (défaut : le preset), un par entraînement")
    ap.add_argument("--patience", type=int, default=10, help="arrêt après N époques sans meilleure valid")
    args = ap.parse_args()

    clip_dir = CLIPS_DIR / args.preset
    ckpt_dir = DATA_DIR / "checkpoints" / (args.run or args.preset)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.overfit:
        train_set = valid_set = ClipDataset(clip_dir, "train.csv", limit=args.overfit)
    else:
        train_set, valid_set = ClipDataset(clip_dir, "train.csv"), ClipDataset(clip_dir, "valid.csv")
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers,
                       pin_memory=device == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_args)

    stats = np.load(clip_dir / "stats.npz")
    model = AcousticCRNN(n_mels=len(stats["mean"]), lstm_hidden=args.hidden)
    model.mean.copy_(torch.from_numpy(stats["mean"])[:, None])
    model.std.copy_(torch.from_numpy(stats["std"])[:, None])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=BLANK_ID, reduction="none", zero_infinity=True)

    start, best, best_epoch = 0, float("inf"), -1
    if args.resume:
        ckpt = torch.load(ckpt_dir / "last.pt", map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start, best = ckpt["epoch"] + 1, ckpt["best"]
        best_epoch = ckpt.get("best_epoch", ckpt["epoch"])  # .get : checkpoints d'avant l'early stopping
    history = ckpt_dir / "history.csv"
    if not args.resume or not history.exists():
        history.write_text("epoch,train_loss,valid_loss,lr,seconds\n")
    print(f"{len(train_set)} clips train, {len(valid_set)} valid, {device}, -> {ckpt_dir}")

    for epoch in range(start, args.epochs):
        t = time.time()
        train_loss = run_epoch(model, train_loader, ctc, device, optimizer, desc=f"époque {epoch} train")
        valid_loss = run_epoch(model, valid_loader, ctc, device, desc=f"époque {epoch} valid")
        improved = valid_loss < best
        if improved:
            best, best_epoch = valid_loss, epoch
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "best": best, "best_epoch": best_epoch, "args": vars(args)}
        torch.save(ckpt, ckpt_dir / "last.pt")
        if improved:
            torch.save(ckpt, ckpt_dir / "best.pt")
        seconds = time.time() - t
        with open(history, "a") as f:
            f.write(f"{epoch},{train_loss:.5f},{valid_loss:.5f},{optimizer.param_groups[0]['lr']},{seconds:.1f}\n")
        print(f"époque {epoch:3}  train {train_loss:.3f}  valid {valid_loss:.3f}  "
              f"{'*' if improved else ' '}  {seconds:.0f} s", flush=True)
        if epoch - best_epoch >= args.patience:
            print(f"early stopping : pas de meilleure valid depuis l'époque {best_epoch} ({best:.3f})")
            break


if __name__ == "__main__":
    with EmissionsTracker(project_name=Path(__file__).stem):
        main()
