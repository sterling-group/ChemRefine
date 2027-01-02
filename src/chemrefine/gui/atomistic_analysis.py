"""Postprocessing of isolated, atom-ordered molecular trajectories and biased windows."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from chemrefine.errors import ConfigError

Array = NDArray[np.float64]
Row = dict[str, Any]


def wham(counts: Array, reduced_bias: Array) -> tuple[Array, int]:
    """Solve binned WHAM in log space. Call only with overlapping, populated windows.

    Columns are populated bins. Bias energies are in units of kBT. The normalized
    log probability fixes the gauge of the dimensionless window offsets.
    """
    n = np.log(counts.sum(axis=1))
    h = np.log(counts.sum(axis=0))
    f = np.zeros(len(n))
    for iteration in range(1, 4001):
        log_p = h - logsumexp((n + f)[:, None] - reduced_bias, axis=0)
        log_p -= logsumexp(log_p)
        new = -logsumexp(log_p - reduced_bias, axis=1)
        if np.max(np.abs(new - f)) < 1e-9:
            return np.asarray(log_p, dtype=float), iteration
        f = new
    return np.empty(0), 0


def profile(spec: Row, windows: list[Row]) -> Row:
    """Estimate a relative distance PMF over sampled bins, retaining every histogram."""
    values = np.array([w["samples"] for w in windows], dtype=float)
    edges = np.histogram_bin_edges(values.ravel(), bins=spec["bins"])
    x = (edges[1:] + edges[:-1]) / 2
    counts = np.array([np.histogram(v, bins=edges)[0] for v in values], dtype=float)
    total = counts.sum(axis=0)
    keep = total > 0
    report: Row = {
        "distance": x.tolist(),
        "counts": counts.astype(int).tolist(),
        "total": total.astype(int).tolist(),
        "kj": [],
        "method": "",
        "issue": "",
        "overlap": [],
    }
    if spec["method"] == "trajectory" or not spec["friction"]:
        report["issue"] = "Only occupancies are reported without a known canonical protocol."
        return report
    if keep.sum() < 2 or values.shape[1] < max(20, spec["bins"]):
        report["issue"] = "Too few samples or occupied bins to estimate a free energy."
        return report
    rt = spec["kb"] * spec["temperature"]
    if spec["mode"] == "umbrella":
        normalized = counts / counts.sum(axis=1)[:, None]
        overlap = np.minimum(normalized[:-1], normalized[1:]).sum(axis=1)
        report["overlap"] = overlap.tolist()
        report["method"] = "Umbrella · WHAM"
        if (overlap <= 0).any():
            report["issue"] = (
                "Adjacent windows lack histogram overlap. Add windows or sample longer."
            )
            return report
        reduced = 0.5 * spec["spring"] * (x[keep] - np.array(spec["centers"])[:, None]) ** 2 / rt
        log_p, iterations = wham(counts[:, keep], reduced)
        report["iterations"] = iterations
        if not iterations:
            report["issue"] = "WHAM did not converge. Inspect the overlap and sampling."
            return report
        free = -rt * log_p
    elif spec["mode"] == "meta":
        report["method"] = "Standard metadynamics · negative final bias"
        hills = np.array(windows[0]["hills"])
        if len(hills) < 2:
            report["issue"] = "Deposit at least two hills before inspecting the bias estimate."
            return report
        free = -spec["height"] * np.exp(-0.5 * ((x[keep, None] - hills) / spec["width"]) ** 2).sum(
            axis=1
        )
    else:
        report["method"] = "Unbiased distance histogram"
        free = -rt * np.log(total[keep] / total.sum())
    active = iter(((free - free.min()) * spec["ev_kj"]).tolist())
    report["kj"] = [next(active) if present else None for present in keep]
    return report


def _fit(moving: Array, reference: Array) -> Array:
    """Fit one or more centered coordinate sets without permuting atoms or reflecting."""
    u, _, vh = np.linalg.svd(moving.swapaxes(-1, -2) @ reference)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vh))[..., None]
    return np.asarray(moving @ (u @ vh), dtype=float)


def _clusters(centered: Array, limit: float) -> tuple[list[Row], list[int]]:
    """Assign each frame once to its nearest existing leader within the RMSD cutoff."""
    leaders: list[int] = []
    assignments: list[int] = []
    sizes: list[int] = []
    for i, frame in enumerate(centered):
        if leaders:
            diff = _fit(centered[leaders], frame) - frame
            rmsd = np.linalg.norm(diff, axis=(1, 2)) / math.sqrt(len(frame))
            k = int(np.argmin(rmsd))
            if rmsd[k] <= limit:
                sizes[k] += 1
                assignments.append(k)
                continue
        assignments.append(len(leaders))
        leaders.append(i)
        sizes.append(1)
    return [{"frame": i, "size": n} for i, n in zip(leaders, sizes, strict=True)], assignments


def _verify(spec: Row, data: Row) -> None:
    """Match the scheduled frames, step times and distances before replay or export."""
    windows = data["windows"]
    rows = data["rows"]
    per = 1 + spec["steps"] // spec["stride"]
    centers = spec["centers"] if spec["mode"] == "umbrella" else [None]
    expected = spec["steps"] - spec["discard"]
    valid = len(windows) == len(centers) and len(rows) == per * len(centers)
    if not valid:
        raise ConfigError("Incomplete trajectory.")
    for i, w in enumerate(windows):
        samples = w["samples"]
        hills = samples[spec["pace"] - 1 :: spec["pace"]] if spec["mode"] == "meta" else []
        if w["center"] != centers[i] or len(samples) != expected or w["hills"] != hills:
            raise ConfigError("Incomplete sampling record.")
    for i, row in enumerate(rows):
        win, t = divmod(i, per)
        step = t * spec["stride"]
        xyz = np.asarray(row["positions"])
        if (
            row["window"] != win
            or row["step"] != step
            or row["time_fs"] != step * spec["dt"]
            or xyz.shape != (len(spec["symbols"]), 3)
            or not np.isfinite(xyz).all()
            or (step == 0 and row["positions"] != spec["positions"])
            or not math.isclose(
                math.dist(xyz[spec["first"] - 1], xyz[spec["second"] - 1]), row["distance"]
            )
            or (
                step > spec["discard"]
                and windows[win]["samples"][step - spec["discard"] - 1] != row["distance"]
            )
        ):
            raise ConfigError("Trajectory coordinates and distances disagree.")


def _landscape(spec: Row, rows: list[Row]) -> Row | None:
    """Unsmoothed joint occupancy PMF for equilibrated, saved, unbiased NVT frames."""
    if spec["mode"] != "plain" or spec["method"] == "trajectory" or not spec["friction"]:
        return None
    points = np.array([(r["distance"], r["radius"]) for r in rows if r["step"] > spec["discard"]])
    if len(points) < 64 or len(spec["masses"]) < 3 or (np.ptp(points, axis=0) < 1e-9).any():
        return None
    size = min(spec["bins"], int(math.sqrt(len(points) / 4)))
    counts, x, y = np.histogram2d(points[:, 0], points[:, 1], bins=size)
    rt = spec["kb"] * spec["temperature"] * spec["ev_kj"]
    kj = [[float(-rt * math.log(c / counts.max())) if c else None for c in line] for line in counts]
    return {
        "distance_edges": x.tolist(),
        "rg_edges": y.tolist(),
        "counts": counts.astype(int).tolist(),
        "kj": kj,
    }


def analyze(spec: Row, data: Row) -> Row:
    """Add all-frame geometry statistics and a separate post-equilibration profile."""
    _verify(spec, data)
    rows = data["rows"]
    xyz = np.array([r["positions"] for r in rows])
    centered = xyz - xyz.mean(axis=1, keepdims=True)
    fitted = _fit(centered, centered[0])
    rmsd = np.linalg.norm(fitted - fitted[0], axis=(1, 2)) / math.sqrt(xyz.shape[1])
    rmsf = np.sqrt(fitted.var(axis=0).sum(axis=1))
    weights = np.array(spec["masses"])
    centered_mass = xyz - np.average(xyz, axis=1, weights=weights)[:, None, :]
    radii = np.sqrt(np.average((centered_mass**2).sum(axis=2), weights=weights, axis=1))
    clusters, assignment = _clusters(centered, spec["cutoff"])
    for i, row in enumerate(rows):
        row.update(rmsd=float(rmsd[i]), radius=float(radii[i]), cluster=assignment[i])
    return {
        "clusters": clusters,
        "rmsf": rmsf.tolist(),
        "profile": profile(spec, data["windows"]),
        "landscape": _landscape(spec, rows),
        "per_window": 1 + spec["steps"] // spec["stride"],
    }
