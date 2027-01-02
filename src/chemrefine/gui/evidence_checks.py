"""Paired validation, repeatable intervals, provenance coverage and numerical drift."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from typing import Any

import numpy as np

from chemrefine.catalog_models import digest
from chemrefine.errors import ConfigError
from chemrefine.gui import study_analysis, transfer_study

Row = dict[str, Any]
_FIELDS = "case,method,version,quantity,unit,value,reference,source,converged,s2,multiplicity"
_UNITS = {"kcal/mol", "kJ/mol", "eV", "Ha", "A", "cm-1", "ppm", "%", "1"}
_FLAGS = ("yes", "no", "unknown")


def _measure(x: Any) -> float:
    """Reject fabricated nonfinite comparisons and unreasonable magnitude."""
    y = float(x)
    if not math.isfinite(y) or abs(y) > 1e10:
        raise ConfigError("Check the finite reference and calculated quantities.")
    return y


def _stats(vals: list[float]) -> Row:
    """Compute deterministic percentile intervals by resampling cases."""
    a = np.array(vals)
    result: Row = {
        "count": len(vals),
        "mae": float(np.abs(a).mean()),
        "bias": float(a.mean()),
        "rmse": float(np.sqrt((a**2).mean())),
        "intervals": {},
    }
    if len(vals) > 1:
        b = np.random.default_rng(131).choice(a, size=(1500, len(a)))
        for key, column in (
            ("mae", np.abs(b).mean(axis=1)),
            ("bias", b.mean(axis=1)),
            ("rmse", np.sqrt((b * b).mean(axis=1))),
        ):
            result["intervals"][key] = np.percentile(column, [2.5, 97.5]).tolist()
    return result


def _archive(payload: Row) -> list[Row]:
    """Reopen the archived selections with the same composition checks as Studies."""
    model = study_analysis.Benchmark.model_validate(payload)
    if not model.confirmed:
        raise ConfigError("Confirm the reference sign, units and comparability first.")
    score = study_analysis.benchmark(model)
    return [
        {
            "case": x["case"],
            "method": x["column"],
            "version": str(x["method"]),
            "quantity": model.field,
            "unit": "kcal/mol",
            "value": x["change"],
            "reference": x["reference"],
            "source": x["citation"],
            "converged": "unknown" if x["unconfirmed"] else "yes",
            "identity": x["revision"],
        }
        for x in score["rows"]
    ]


def _parse_csv(text: str) -> list[Row]:
    """Each row is one matched scalar using a single declared convention."""
    if len(text) > 1024**2:
        raise ConfigError("Limit comparisons to 1 MiB.")
    reader = csv.DictReader(io.StringIO(text.strip().removeprefix("\ufeff")))
    if reader.fieldnames != _FIELDS.split(","):
        raise ConfigError("Use the template header order including the two optional spin columns.")
    data = []
    for x in reader:
        if None in x or any(
            v is None or len(v) > 320 or not v.strip().isprintable() for v in x.values()
        ):
            raise ConfigError("Check the number and length of CSV fields.")
        data.append({k: v.strip() for k, v in x.items()})
    return data


def check(data: Row) -> Row:
    """Never pool quantities, units, references, failed cases or unmatched subsets."""
    if data.get("archive"):
        rows = _archive(data["archive"])
    elif data.get("example"):
        h = transfer_study.result("example")
        rows = [
            {
                "case": "H3",
                "method": "CASSCF(3,3)",
                "version": "Recorded",
                "quantity": "electronic barrier",
                "unit": "kJ/mol",
                "value": h["barrier"],
                "reference": h["literature"],
                "source": h["doi"],
                "converged": "yes",
                "s2": h["frames"][2]["doublet"]["spin_square"],
                "multiplicity": 2,
                "identity": h["digest"],
            }
        ]
    else:
        rows = _parse_csv(data["csv"])
    if not 1 <= len(rows) <= 2000:
        raise ConfigError("Compare 1 to 2,000 rows.")
    drift = _measure(data.get("tolerance", 0.05))
    if drift < 0:
        raise ConfigError("Specify a nonnegative drift tolerance.")
    indexes: dict[tuple[str, str, str], Row] = {}
    references: dict[str, tuple[float, str]] = {}
    methods: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in rows:
        case, m, v = r["case"], r["method"], r["version"]
        val, ref = _measure(r["value"]), _measure(r["reference"])
        r.update(value=val, reference=ref, error=val - ref)
        if not all((case, m, v, r["quantity"], r["source"])) or r["unit"] not in _UNITS:
            raise ConfigError(
                "Include case, method, version, quantity, supported unit and reference."
            )
        if (r["unit"], r["quantity"]) != (rows[0]["unit"], rows[0]["quantity"]):
            raise ConfigError("Keep each comparison to one physical quantity and unit.")
        if references.setdefault(case, (ref, r["source"])) != (ref, r["source"]):
            raise ConfigError("Case reference values and citations must agree.")
        if (case, m, v) in indexes:
            raise ConfigError("Duplicate method, version and case.")
        indexes[case, m, v] = r
        group = methods[m, v]
        issues = []
        if r["converged"] not in _FLAGS:
            raise ConfigError("Use yes, no or unknown for convergence.")
        if r["converged"] != "yes":
            issues.append(
                "Unconverged" if r["converged"] == "no" else "Missing convergence evidence"
            )
        if str(r.get("s2", "")) or str(r.get("multiplicity", "")):
            s = (_measure(r["multiplicity"]) - 1) / 2
            if not 0 <= s <= 50 or s * 2 != int(s * 2):
                raise ConfigError("Invalid spin multiplicity.")
            error = _measure(r["s2"]) - s * (s + 1)
            r["spin_error"] = error
            if abs(error) > 0.1:
                issues.append("Check spin expectation")
        r["issues"] = issues
        if not issues:
            group[case] = val - ref
    paired = sorted(set.intersection(*(set(cases) for cases in methods.values())))
    summaries = [
        {
            "method": m,
            "version": v,
            "eligible": len(a),
            "coverage": len(a) / len(references),
            "paired": _stats([a[x] for x in paired]) if paired else None,
        }
        for (m, v), a in methods.items()
    ]
    baseline = data.get("baseline", "")
    differences = []
    if baseline:
        if not any(x["version"] == baseline for x in rows):
            raise ConfigError("Choose a baseline version in the table.")
        for r in rows:
            refrow = indexes.get((r["case"], r["method"], baseline))
            if r["version"] != baseline and refrow and not r["issues"] and not refrow["issues"]:
                difference = r["value"] - refrow["value"]
                differences.append(
                    {
                        "case": r["case"],
                        "method": r["method"],
                        "version": r["version"],
                        "change": difference,
                        "regression": abs(r["error"]) - abs(refrow["error"]) > drift,
                        "changed": abs(difference) > drift,
                    }
                )
    return {
        "summary": summaries,
        "rows": rows,
        "paired": len(paired),
        "cases": len(references),
        "unit": rows[0]["unit"],
        "quantity": rows[0]["quantity"],
        "drift": differences,
        "baseline": baseline,
        "tolerance": drift,
        "fingerprint": digest(rows),
        "origin": "Archive"
        if data.get("archive")
        else "Recorded"
        if data.get("example")
        else "User CSV",
    }


def history() -> Row:
    """Compare past desktop qualification cases only when the reference and host target match."""
    import json
    import os
    import re

    from chemrefine import io as files
    from chemrefine import paths, portable_files, qualification
    from chemrefine.errors import ChemRefineError

    folder = paths.data_home() / "validation"
    reports: list[Row] = []
    damaged = 0
    for file, directory in files.tree_entries(folder):
        if directory or not re.fullmatch(r"[0-9a-f]{24}\.json", file.name):
            continue
        try:
            with files.readonly_fd(file) as fd:
                if not portable_files.is_private(fd) or os.fstat(fd).st_size > 1024**2:
                    raise ValueError
                with os.fdopen(os.dup(fd), "rb") as stream:
                    data = json.load(stream)
            if not isinstance(data, dict) or data.get("schema") != qualification.SCHEMA:
                raise ValueError
            run = {
                k: str(data[k])[:140]
                for k in ("build", "suite", "version", "revision", "target", "reference_sha256")
            }
            results: list[Row] = []
            for item in data["cases"]:
                observed = _measure(item["observed"])
                ref = _measure(item["reference"])
                tol = _measure(item["tolerance"])
                if tol < 0:
                    raise ValueError
                results.append(
                    {
                        "title": str(item["title"])[:140],
                        "case": str(item["id"])[:140],
                        "unit": str(item["unit"])[:40],
                        "reference": ref,
                        "value": observed,
                        "error": observed - ref,
                        "tolerance": tol,
                        "passed": abs(observed - ref) <= tol,
                    }
                )
            if not results:
                raise ValueError
            reports.append(
                {
                    **run,
                    "created": int(data["created"]),
                    "cases": results,
                    "passed": sum(c["passed"] for c in results),
                    "id": file.stem,
                }
            )
        except (
            OSError,
            ValueError,
            TypeError,
            ConfigError,
            KeyError,
            OverflowError,
            ChemRefineError,
        ):
            damaged += 1
    reports.sort(key=lambda r: r["created"], reverse=True)
    comparisons = []
    seen = {}
    for item in reports:
        key = (item["suite"], item["target"], item["reference_sha256"])
        if key not in seen:
            seen[key] = item
            continue
        recent = seen[key]
        if recent["revision"] == item["revision"] and recent["build"] == item["build"]:
            continue
        for case in recent["cases"]:
            previous = next(
                (
                    c
                    for c in item["cases"]
                    if all(c[k] == case[k] for k in ("case", "unit", "reference", "tolerance"))
                ),
                None,
            )
            if previous:
                comparisons.append(
                    {
                        "suite": item["suite"],
                        "from": item["build"],
                        "to": recent["build"],
                        "case": case["title"],
                        "unit": case["unit"],
                        "change": case["value"] - previous["value"],
                        "regressed": previous["passed"] and not case["passed"],
                        "passed": case["passed"],
                    }
                )
        seen[key] = item
    return {"reports": reports[:50], "damaged": damaged, "comparisons": comparisons[:500]}
