"""Training, evaluation and checkpoint helpers."""

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.torch_version import TorchVersion
from torch.utils.data import DataLoader

from utils.dataset import SectionDataset, make_direction_batches
from utils.metrics import confusion_matrix, mean_iou

WARMUP_START_FACTOR = 0.1  # warm-up starts at 10% of the learning rate


def set_seed(seed: int) -> None:
    """Fix the seeds of Python, NumPy and PyTorch, and ask cuDNN for deterministic kernels.

    Bitwise-identical results across different GPUs are still not guaranteed.

    Parameters
    ----------
    seed : int
        Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the first CUDA GPU if there is one, otherwise the CPU.

    Returns
    -------
    torch.device
        Device for the experiments.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_scheduler(optimizer: torch.optim.Optimizer, n_epochs: int,
                   warmup_epochs: int) -> torch.optim.lr_scheduler.LRScheduler:
    """Cosine decay of the learning rate per epoch, optionally after a linear warm-up.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer whose learning rate is scheduled.
    n_epochs : int
        Total number of epochs.
    warmup_epochs : int
        Epochs of linear warm-up from 10% of the learning rate (0 = no warm-up).
        Capped at n_epochs - 1 so the cosine part always has at least one epoch.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        Scheduler to step once per epoch.
    """
    warmup_epochs = min(warmup_epochs, n_epochs - 1)
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=WARMUP_START_FACTOR,
                                               total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - warmup_epochs)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine],
                                                 milestones=[warmup_epochs])


def make_loader(dataset: SectionDataset, batch_size: int, device: torch.device,
                rng: np.random.Generator | None = None) -> DataLoader:
    """Build a DataLoader whose batches hold sections of a single direction.

    Parameters
    ----------
    dataset : SectionDataset
        Sections to load.
    batch_size : int
        Maximum sections per batch.
    device : torch.device
        Target device (pinned memory speeds up copies to a GPU).
    rng : np.random.Generator or None
        Shuffle sections and batches if given.

    Returns
    -------
    DataLoader
        Loader over the dataset.
    """
    batches = make_direction_batches(dataset.items, batch_size, rng)
    # num_workers=0: data is already in memory, and a single process keeps
    # the augmentation random generator reproducible
    return DataLoader(dataset, batch_sampler=batches, num_workers=0,
                      pin_memory=(device.type == "cuda"))


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_function: nn.Module, device: torch.device) -> float:
    """Train the model for one pass over the loader.

    Parameters
    ----------
    model : nn.Module
        Segmentation network.
    loader : DataLoader
        Training batches.
    optimizer : torch.optim.Optimizer
        Optimizer.
    loss_function : nn.Module
        Pixel-wise loss with mean reduction.
    device : torch.device
        Device of the model.

    Returns
    -------
    float
        Mean loss per pixel over the epoch.
    """
    model.train()
    loss_sum = 0.0
    n_pixels = 0
    for sections, label_sections in loader:
        sections = sections.to(device)  # (batch, 1, depth, width)
        label_sections = label_sections.to(device)  # (batch, depth, width)
        optimizer.zero_grad()
        logits = model(sections)  # (batch, n_classes, depth, width)
        loss = loss_function(logits, label_sections)
        loss.backward()
        optimizer.step()
        # weight by pixels because inline and crossline batches differ in size
        loss_sum += loss.item() * label_sections.numel()
        n_pixels += label_sections.numel()
    return loss_sum / n_pixels


def evaluate(model: nn.Module, loader: DataLoader, loss_function: nn.Module,
             device: torch.device, n_classes: int) -> dict:
    """Evaluate the model on every batch of a loader.

    Parameters
    ----------
    model : nn.Module
        Segmentation network.
    loader : DataLoader
        Evaluation batches.
    loss_function : nn.Module
        Pixel-wise loss with mean reduction.
    device : torch.device
        Device of the model.
    n_classes : int
        Number of classes.

    Returns
    -------
    dict
        "loss" (mean per pixel), "n_pixels" and "confusion" (n_classes, n_classes).
    """
    model.eval()
    loss_sum = 0.0
    n_pixels = 0
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.no_grad():
        for sections, label_sections in loader:
            sections = sections.to(device)
            label_sections = label_sections.to(device)
            logits = model(sections)
            loss = loss_function(logits, label_sections)
            loss_sum += loss.item() * label_sections.numel()
            n_pixels += label_sections.numel()
            predicted = logits.argmax(dim=1)  # (batch, depth, width)
            matrix += confusion_matrix(predicted.cpu().numpy(), label_sections.cpu().numpy(), n_classes)
    return {"loss": loss_sum / n_pixels, "n_pixels": n_pixels, "confusion": matrix}


def evaluate_directions(model: nn.Module, loaders: dict, loss_function: nn.Module,
                        device: torch.device, n_classes: int) -> dict:
    """Evaluate on several loaders (one per direction) and on their union.

    Parameters
    ----------
    model : nn.Module
        Segmentation network.
    loaders : dict
        Direction name -> DataLoader.
    loss_function : nn.Module
        Pixel-wise loss with mean reduction.
    device : torch.device
        Device of the model.
    n_classes : int
        Number of classes.

    Returns
    -------
    dict
        Direction name -> result of ``evaluate``, plus "combined" for all loaders together.
    """
    results = {}
    combined_loss_sum = 0.0
    combined_pixels = 0
    combined_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for direction in loaders:
        result = evaluate(model, loaders[direction], loss_function, device, n_classes)
        results[direction] = result
        combined_loss_sum += result["loss"] * result["n_pixels"]
        combined_pixels += result["n_pixels"]
        combined_matrix += result["confusion"]
    results["combined"] = {
        "loss": combined_loss_sum / combined_pixels,
        "n_pixels": combined_pixels,
        "confusion": combined_matrix,
    }
    return results


def copy_state_to_cpu(model: nn.Module) -> dict:
    """Copy the model weights to CPU memory, detached from training.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch model.

    Returns
    -------
    dict
        Parameter name -> CPU tensor.
    """
    state = {}
    for name, tensor in model.state_dict().items():
        state[name] = tensor.detach().cpu().clone()
    return state


def fit(model: nn.Module, train_dataset: SectionDataset, val_loaders: dict,
        loss_function: nn.Module, optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler, n_epochs: int, batch_size: int,
        seed: int, device: torch.device, n_classes: int) -> tuple[list[dict], dict, int]:
    """Train for a fixed number of epochs and keep the weights with the best validation mIoU.

    Parameters
    ----------
    model : nn.Module
        Segmentation network, already on ``device``.
    train_dataset : SectionDataset
        Training sections (with augmentation).
    val_loaders : dict
        Direction name -> validation DataLoader.
    loss_function : nn.Module
        Pixel-wise loss with mean reduction.
    optimizer : torch.optim.Optimizer
        Optimizer.
    scheduler : torch.optim.lr_scheduler.LRScheduler
        Learning-rate schedule, stepped once per epoch.
    n_epochs : int
        Number of epochs.
    batch_size : int
        Sections per batch.
    seed : int
        Seed of the batch-shuffling generator.
    device : torch.device
        Device of the model.
    n_classes : int
        Number of classes.

    Returns
    -------
    tuple[list[dict], dict, int]
        History (one dict per epoch), best weights (on CPU) and best epoch (1-based).
    """
    rng = np.random.default_rng(seed)
    history = []
    best_state = copy_state_to_cpu(model)
    best_miou = -1.0
    best_epoch = 0
    for epoch in range(1, n_epochs + 1):
        start_time = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loader = make_loader(train_dataset, batch_size, device, rng)
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_function, device)
        scheduler.step()

        val_results = evaluate_directions(model, val_loaders, loss_function, device, n_classes)
        epoch_record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "val_loss": val_results["combined"]["loss"],
            "val_miou": mean_iou(val_results["combined"]["confusion"]),
        }
        for direction in val_loaders:
            epoch_record[f"val_miou_{direction}"] = mean_iou(val_results[direction]["confusion"])
        epoch_record["seconds"] = time.perf_counter() - start_time
        history.append(epoch_record)

        message = ""
        if epoch_record["val_miou"] > best_miou:
            best_miou = epoch_record["val_miou"]
            best_epoch = epoch
            best_state = copy_state_to_cpu(model)
            message = " | best so far"
        print(f"Epoch {epoch:3d}/{n_epochs} | lr {learning_rate:.2e} | "
              f"train loss {train_loss:.4f} | val loss {epoch_record['val_loss']:.4f} | "
              f"val mIoU {epoch_record['val_miou']:.4f} | {epoch_record['seconds']:.0f} s{message}")
    return history, best_state, best_epoch


def fit_fixed_epochs(model: nn.Module, train_dataset: SectionDataset, loss_function: nn.Module,
                     optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
                     n_epochs: int, batch_size: int, seed: int,
                     device: torch.device) -> tuple[list[dict], dict]:
    """Train for a fixed number of epochs without validation and keep the final weights.

    Same batches, augmentation and schedule as ``fit`` (the batch-shuffling generator is
    seeded the same way); only the per-epoch validation and the epoch selection are left out.

    Parameters
    ----------
    model : nn.Module
        Segmentation network, already on ``device``.
    train_dataset : SectionDataset
        Training sections (with augmentation).
    loss_function : nn.Module
        Pixel-wise loss with mean reduction.
    optimizer : torch.optim.Optimizer
        Optimizer.
    scheduler : torch.optim.lr_scheduler.LRScheduler
        Learning-rate schedule, stepped once per epoch.
    n_epochs : int
        Number of epochs.
    batch_size : int
        Sections per batch.
    seed : int
        Seed of the batch-shuffling generator.
    device : torch.device
        Device of the model.

    Returns
    -------
    tuple[list[dict], dict]
        History (epoch, learning rate, training loss, seconds) and final weights (on CPU).
    """
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, n_epochs + 1):
        start_time = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loader = make_loader(train_dataset, batch_size, device, rng)
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_function, device)
        scheduler.step()
        epoch_record = {"epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss,
                        "seconds": time.perf_counter() - start_time}
        history.append(epoch_record)
        print(f"Epoch {epoch:3d}/{n_epochs} | lr {learning_rate:.2e} | train loss {train_loss:.4f} | "
              f"{epoch_record['seconds']:.0f} s")
    return history, copy_state_to_cpu(model)


def overfit_check(model: nn.Module, sections: torch.Tensor, label_sections: torch.Tensor,
                  optimizer: torch.optim.Optimizer, loss_function: nn.Module,
                  n_steps: int, device: torch.device) -> list[float]:
    """Train repeatedly on one small batch; the loss should fall close to zero.

    A pipeline that cannot memorize two sections has a bug (labels, shapes, loss).

    Parameters
    ----------
    model : nn.Module
        A fresh network used only for this check.
    sections : torch.Tensor
        Shape (batch, 1, depth, width).
    label_sections : torch.Tensor
        Shape (batch, depth, width).
    optimizer : torch.optim.Optimizer
        Optimizer of ``model``.
    loss_function : nn.Module
        Pixel-wise loss.
    n_steps : int
        Number of optimization steps.
    device : torch.device
        Device of the model.

    Returns
    -------
    list[float]
        Loss at every step.
    """
    model.train()
    sections = sections.to(device)
    label_sections = label_sections.to(device)
    losses = []
    for step in range(n_steps):
        optimizer.zero_grad()
        loss = loss_function(model(sections), label_sections)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def predict_section(model: nn.Module, section: np.ndarray, device: torch.device) -> np.ndarray:
    """Predict the facies of one section.

    Parameters
    ----------
    model : nn.Module
        Trained segmentation network.
    section : np.ndarray
        Normalized seismic section, shape (depth, width).
    device : torch.device
        Device of the model.

    Returns
    -------
    np.ndarray
        Predicted labels, shape (depth, width).
    """
    model.eval()
    section_tensor = torch.from_numpy(section.astype(np.float32))
    section_tensor = section_tensor.unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, depth, width)
    with torch.no_grad():
        logits = model(section_tensor)
    return logits.argmax(dim=1)[0].cpu().numpy()


def save_checkpoint(path: Path, model_state: dict, config: dict, history: list[dict],
                    best_epoch: int) -> None:
    """Save weights, configuration and history; refuse to overwrite.

    Parameters
    ----------
    path : Path
        Destination, e.g. ``checkpoints/unet_seed0.pt``.
    model_state : dict
        Model weights.
    config : dict
        Hyperparameters and environment of the run.
    history : list[dict]
        Per-epoch training history.
    best_epoch : int
        Epoch of the saved weights.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; checkpoints are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model_state,
        "config": config,
        "history": history,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a checkpoint written by ``save_checkpoint``.

    Parameters
    ----------
    path : Path
        Checkpoint file.
    device : torch.device
        Device for the weights.

    Returns
    -------
    dict
        Keys "model_state", "config", "history" and "best_epoch".
    """
    # the config stores torch.__version__, a TorchVersion (a str subclass) that the
    # weights-only unpickler rejects unless it is explicitly allowed
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path, map_location=device, weights_only=True)
