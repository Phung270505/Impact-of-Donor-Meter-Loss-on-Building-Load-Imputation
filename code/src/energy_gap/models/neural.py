"""Original PyPOTS backbones with audited masking and reversible normalization."""

from __future__ import annotations
import importlib
import importlib.util
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from energy_gap.models.classical import preserve
from energy_gap.pipeline.progress import publish_progress


def backbone(architecture):
    root = Path(importlib.util.find_spec("pypots").origin).parent
    prefix = "_energy_gap_pypots"
    for suffix in ("", ".nn", ".nn.modules"):
        name = prefix + suffix
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [
                str(root.joinpath(*suffix.strip(".").split(".")))
                if suffix
                else str(root)
            ]
            sys.modules[name] = module
    return getattr(
        importlib.import_module(prefix + f".nn.modules.{architecture}.backbone"),
        "Backbone" + architecture.upper(),
    )


def saits_backbone():
    return backbone("saits")


def time_deltas(mask):
    """Elapsed grid steps since previous observation; reverse must be recomputed."""
    delta = torch.zeros_like(mask)
    for t in range(1, mask.shape[1]):
        delta[:, t] = 1 + (1 - mask[:, t - 1]) * delta[:, t - 1]
    return delta


class SAITSImputer:
    architecture = "saits"

    def __init__(self, seed=11, **params):
        self.seed, self.params = seed, params

    def _build(self):
        hidden, heads = self.params.get("hidden", 32), self.params.get("heads", 4)
        if self.architecture == "brits":
            self.net = backbone("brits")(self.steps, self.n_features, hidden).to(
                self.device
            )
        else:
            self.net = saits_backbone()(
                self.steps,
                self.n_features,
                self.params.get("layers", 2),
                hidden,
                heads,
                hidden // heads,
                hidden // heads,
                hidden * 4,
                self.params.get("dropout", 0.0),
                0.0,
            ).to(self.device)

    def _forward(self, x):
        if self.architecture == "brits":
            directions = {}
            for key, xx in (("forward", x), ("backward", x.flip(1))):
                mask = torch.isfinite(xx).float()
                directions[key] = dict(
                    X=torch.nan_to_num(xx), missing_mask=mask, deltas=time_deltas(mask)
                )
            result = self.net(directions)
            return result[0], result
        attention = (1 - torch.eye(x.shape[1], device=x.device)).unsqueeze(0)
        result = self.net(torch.nan_to_num(x), torch.isfinite(x).float(), attention)
        return result[2], result

    def prepare_context(self, observed):
        mode = self.params.get("normalization", "train_standard")
        if mode == "legacy_meanabs":
            return np.zeros_like(self.scale), self.scale.copy()
        if mode == "train_standard":
            return self.center.copy(), self.std.copy()
        if mode != "observed_context":
            raise ValueError(f"Unknown normalization: {mode}")
        good = np.isfinite(observed)
        count = good.sum(0)
        mean = np.where(good, observed, 0).sum(0) / np.maximum(count, 1)
        variance = np.where(good, (observed - mean) ** 2, 0).sum(0) / np.maximum(
            count, 1
        )
        mean = np.where(count >= 2, mean, self.center)
        scale = np.where(count >= 2, np.sqrt(variance), self.std)
        scale = np.maximum(scale, np.maximum(0.05 * self.std, 1.0))
        return mean, scale

    def fit(self, frame, samples, validation):
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.params.get("cpu_threads", 6))
        self.device = self.params.get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"{self.architecture.upper()} requires CUDA in this configuration"
            )
        self.scale = np.maximum(frame.abs().mean().to_numpy(dtype=float), 1.0)
        self.center = frame.mean().to_numpy(dtype=float)
        self.std = np.maximum(frame.std().to_numpy(dtype=float), 1.0)
        self.steps, self.n_features = samples[0][0].shape
        self._build()
        optimizer = torch.optim.Adam(
            self.net.parameters(), lr=self.params.get("learning_rate", 1e-3)
        )
        batch, epochs = self.params.get("batch_size", 8), self.params.get("epochs", 50)
        start = time.monotonic()
        best, stale, state = np.inf, 0, None
        self.history = []
        rng = np.random.default_rng(self.seed)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stop = "epochs"
        for epoch in range(epochs):
            self.net.train()
            order = rng.permutation(len(samples))
            position, losses = 0, []
            while position < len(order):
                items = [samples[i] for i in order[position : position + batch]]
                contexts = [self.prepare_context(s[0]) for s in items]
                optimizer.zero_grad(set_to_none=True)
                try:
                    x = torch.as_tensor(
                        np.stack(
                            [(s[0] - mu) / sd for s, (mu, sd) in zip(items, contexts)]
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    truth = torch.as_tensor(
                        np.stack(
                            [
                                np.nan_to_num((s[1] - mu) / sd)
                                for s, (mu, sd) in zip(items, contexts)
                            ]
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    hidden = torch.as_tensor(
                        np.stack([s[2] for s in items]), device=self.device
                    )
                    pred, intermediate = self._forward(x)
                    mit = torch.abs(pred - truth)[hidden].mean()
                    if self.architecture == "brits":
                        loss = mit + intermediate[-1] + intermediate[-2]
                    else:
                        visible = torch.isfinite(x)
                        loss = (
                            mit
                            + sum(
                                torch.abs(p - truth)[visible].mean()
                                for p in intermediate[:3]
                            )
                            / 3
                        )
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite neural loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                    position += len(items)
                    publish_progress(
                        phase=f"{self.architecture.upper()} training",
                        epoch=epoch + 1,
                        completed=epoch + position / len(order),
                        total=epochs,
                        batch_size=batch,
                    )
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    x = truth = hidden = pred = intermediate = loss = mit = None
                    torch.cuda.empty_cache()
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
            self.net.eval()
            energy_errors, power_errors, absolute, count, complete = [], [], 0.0, 0, True
            import itertools

            stream = iter(validation)
            while True:
                group = list(
                    itertools.islice(stream, self.params.get("inference_batch_size", 8))
                )
                if not group:
                    break
                predictions = self.impute_batch([item[0] for item in group])
                for (_, truth_np, hidden_np, _), p in zip(group, predictions):
                    absolute += np.abs((p - truth_np) / self.scale)[hidden_np].sum()
                    count += hidden_np.sum()
                    for j in np.flatnonzero(hidden_np.any(0)):
                        h = hidden_np[:, j]
                        energy_errors.append(
                            abs((p[h, j] - truth_np[h, j]).sum())
                            / (h.sum() * self.scale[j])
                        )
                        power_errors.append(float(np.abs((p[h, j]-truth_np[h, j])/self.scale[j]).mean()))
            val_energy = (
                float(np.mean(energy_errors)) if complete and energy_errors else np.inf
            )
            val_nmae = float(np.mean(power_errors)) if power_errors else np.inf
            val = val_nmae if self.params.get('selection_metric', 'power')=='power' else val_energy
            self.history.append(
                dict(
                    epoch=epoch + 1,
                    loss=float(np.mean(losses)) if losses else None,
                    val_energy_error=val_energy if np.isfinite(val_energy) else None,
                    selection_loss=val if np.isfinite(val) else None,
                    val_nmae=val_nmae if np.isfinite(val_nmae) else None,
                    validation_complete=complete,
                    seconds=time.monotonic() - start,
                    batch_size=batch,
                )
            )
            publish_progress(
                force=True,
                phase=f"{self.architecture.upper()} validation",
                epoch=epoch + 1,
                val_energy_error=val_energy,
                val_nmae=val_nmae,
                completed=epoch + 1,
                total=epochs,
            )
            if val < best:
                best, stale = val, 0
                state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.net.state_dict().items()
                }
            else:
                stale += 1
            if stale >= self.params.get("patience", 5):
                stop = "early_stopping"
                break
        if state is None:
            raise RuntimeError(
                f"{self.architecture.upper()} completed no validation before its resource limit"
            )
        self.net.load_state_dict(state)
        self.net.eval()
        self.training_status = dict(
            stop=stop,
            resource_limited=False,
            converged=stop == "early_stopping",
            seconds=time.monotonic() - start,
            best_validation_loss=best,
            selection_metric=self.params.get('selection_metric', 'power'),
            batch_size=batch,
            normalization=self.params.get("normalization", "train_standard"),
            device=self.device,
            cpu_threads=self.params.get("cpu_threads", 6),
            peak_vram_bytes=torch.cuda.max_memory_allocated()
            if self.device == "cuda"
            else 0,
            source=f"Installed PyPOTS Backbone{self.architecture.upper()}; MIT plus original reconstruction/consistency losses",
            checkpoint_criterion='internal '+self.params.get('selection_metric', 'power')+' error; equal masked-meter/window weights',
        )
        return self

    def impute(self, observed, timestamps, context=None):
        mu, sd = self.prepare_context(observed) if context is None else context
        normalized = (observed - mu) / sd
        good = np.isfinite(observed)
        if not np.allclose(
            (normalized * sd + mu)[good], observed[good], rtol=1e-10, atol=1e-6
        ):
            raise ValueError("Normalization roundtrip failed")
        with torch.no_grad():
            x = torch.as_tensor(
                normalized[None], dtype=torch.float32, device=self.device
            )
            p, _ = self._forward(x)
            return preserve(observed, p[0].cpu().numpy() * sd + mu)

    def impute_batch(self, observations, contexts=None):
        contexts = (
            contexts
            if contexts is not None
            else [self.prepare_context(x) for x in observations]
        )
        result = []
        size = min(self.params.get("inference_batch_size", 8), len(observations))
        position = 0
        with torch.no_grad():
            while position < len(observations):
                items = observations[position : position + size]
                transforms = contexts[position : position + size]
                try:
                    tensor = torch.as_tensor(
                        np.stack(
                            [(x - mu) / sd for x, (mu, sd) in zip(items, transforms)]
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    prediction, _ = self._forward(tensor)
                    values = prediction.cpu().numpy()
                    result.extend(
                        preserve(x, p * sd + mu)
                        for x, p, (mu, sd) in zip(items, values, transforms)
                    )
                    position += len(items)
                except torch.cuda.OutOfMemoryError:
                    tensor = prediction = None
                    torch.cuda.empty_cache()
                    if size == 1:
                        raise
                    size = max(1, size // 2)
        return result

    def __getstate__(self):
        state = self.__dict__.copy()
        net = state.pop("net")
        state["weights"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        return state

    def __setstate__(self, state):
        weights = state.pop("weights")
        self.__dict__.update(state)
        if not hasattr(self, "center"):
            self.center, self.std = np.zeros_like(self.scale), self.scale.copy()
            self.params["normalization"] = "legacy_meanabs"
        torch.set_num_threads(self.params.get("cpu_threads", 6))
        requested = self.params.get("device", "cuda")
        self.device = (
            requested if requested != "cuda" or torch.cuda.is_available() else "cpu"
        )
        self._build()
        self.net.load_state_dict(weights)
        self.net.eval()


class BRITSImputer(SAITSImputer):
    architecture = "brits"
