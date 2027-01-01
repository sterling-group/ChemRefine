"""Read facts from an ORCA input template (the reader half of the ORCA input file).

The writer half — generating the per-structure ``.inp`` — lives in
:mod:`chemrefine.engines.orca.input`. This module only *reads* a template: it infers the
run type (for parser dispatch + NMS), the PAL count, and the ``%maxcore`` memory, in a
single pass.

When a step omits ``operation``, ChemRefine inspects the resolved ORCA template to decide
which parser to use and (for NMS) whether the run optimises a TS and whether it computes
frequencies. An explicit ``operation`` always wins — inspection is the convenience default.

A run kind comes from the ``!`` simple-input keywords and from the ``%`` blocks ORCA accepts
in their place — a relaxed surface scan's ``%geom … Scan … end``, a docking's ``%docker``, a
solvation's ``%solvator``, a trajectory's ``%md``. ORCA ``#`` comments (whole-line *and*
trailing) are stripped first, so a keyword or block that only appears in a comment
(``# add Opt later``) is never mistaken for a real directive. The PAL count is the largest live
``%pal``/``nprocs``/``PALn`` declaration in the template.

The returned :attr:`OrcaInputInfo.operation` is one of the strings
:func:`chemrefine.engines.orca.output.parse_output` already understands
(``opt_sp`` / ``sp`` / ``pes`` / ``goat`` / ``docker`` / ``solvator``), or the name of a
run kind whose output has no reader of its own yet — a reaction path (``irc``), a band of
images (``neb``), a trajectory (``md``) — which the engine reads as its final structure
until a reader joins the dispatch, so a template that names one runs and says what it is.
A run whose last stage is a transition-state optimisation — a relaxed scan refined at its
highest point (``ScanTS``), a band refined at its climbing image (``NEB-TS``) — is that
optimisation (``opt_sp``, flagged :attr:`OrcaInputInfo.is_ts`): the saddle is its product.
With no run-type keyword at all it defaults to ``sp`` — ORCA's own fallback (a single
point).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A relaxed surface scan is a ``Scan`` sub-block inside ``%geom`` → the ``pes`` parser. The
# block's body is what lies between the ``%geom`` opener and the next element of the input —
# another ``%`` block, a ``*`` coordinate section or a ``!`` keyword line — and ``scan`` is
# looked for in that body alone: a path naming ``scan`` in a later block, or a ``scan.xyz``
# on the coordinate line, belongs to a different element. The body is not cut at the first
# ``end`` because the ``Scan`` sub-block closes with one of its own before the block's.
_GEOM_BLOCK_RE = re.compile(r"%geom\b([^%*!]*)", re.IGNORECASE)
_SCAN_TOKEN_RE = re.compile(r"\bscan\b", re.IGNORECASE)

# Whole-token spellings of the two run-type keywords this keys on, as ORCA 6.1.1 accepts
# them. Matched against whole tokens, so a keyword that merely contains one of these
# substrings cannot trip them.
#
# The optimisation prefixes are the convergence levels (``SloppyOpt`` … ``VeryTightOpt``)
# and the Cartesian / external-optimiser variants (``COpt``, ``ExtOpt``). ``ExtOpt`` counts
# as an optimisation because it is one — ORCA runs its own optimiser over gradients from an
# external program, which is what the ExtOpt engines do.
#
# ``TS`` is a separate alternative rather than a suffix on the prefixed forms, because it
# only attaches to the bare keyword: ORCA takes ``OptTS`` and rejects ``TightOptTS``,
# ``COptTS`` and ``ExtOptTS`` outright ("UNRECOGNIZED OR DUPLICATED KEYWORD"). A tightness
# level for a saddle-point search is written as its own keyword — ``! OptTS TightOpt`` —
# which this reads as the two tokens it is. That is also why :attr:`OrcaInputInfo.is_ts`
# can test for the exact token ``optts`` among the optimisation keywords.
_OPT_TOKEN_RE = re.compile(
    r"(?:sloppy|loose|normal|verytight|tight|c|ext)?opt|optts", re.IGNORECASE
)
_FREQ_TOKEN_RE = re.compile(r"(?:num|an)?freq", re.IGNORECASE)

# A frequency calculation is also requested from a ``%freq`` block, by switching its numerical
# or analytical Hessian on (``NumFreq true`` / ``AnFreq true``; ORCA 6.1.1 manual §4.6.4).
# The block's body is read the way ``%geom``'s is — up to the next ``%`` block, ``*``
# coordinate section or ``!`` line — because a ``Hybrid_Hess { … } end`` sub-block may close
# with an ``end`` of its own before the switch. Only ``true`` turns it on: a ``%freq`` that
# sets just a temperature, a difference scheme or a restart requests nothing.
_FREQ_BLOCK_RE = re.compile(r"%freq\b([^%*!]*)", re.IGNORECASE)
_FREQ_SWITCH_RE = re.compile(r"\b(?:num|an)freq\s+true\b", re.IGNORECASE)

# GOAT and its variants (ORCA 6.1.1 manual, Table 4.9), each a whole token: every one of them
# writes the same ``<base>.finalensemble.xyz``, so all six are one run kind to the reader.
_GOAT_TOKEN_RE = re.compile(r"goat(?:-explore|-react|-entropy|-diversity|-coarse)?", re.IGNORECASE)

# The run kinds whose product is many geometries rather than one. Whole-token spellings
# again: the nudged-elastic-band family is one keyword with optional prefixes (the ``Fast``
# and ``Zoom`` variants, a convergence level) and suffixes (``-CI`` climbing image,
# ``-IDPP`` path only); a reaction path is the bare ``IRC``; a trajectory is driven from a
# ``%md … end`` block rather than a keyword.
_NEB_TOKEN_RE = re.compile(r"(?:fast-|zoom-|loose-|tight-)?neb(?:-ci|-idpp)?", re.IGNORECASE)

# The runs whose last stage is a transition-state optimisation, so the saddle is the product
# (ORCA 6.1.1 manual §4.3.3): a relaxed scan whose highest point is refined (``ScanTS``,
# with its ``%geom … Scan`` block), and a band whose climbing image is (``NEB-TS``, with
# any of the band's prefixes). Each is read as the optimisation it ends in.
_TS_RUN_TOKEN_RE = re.compile(r"scants|(?:fast-|zoom-|loose-|tight-)?neb-ts", re.IGNORECASE)
_MD_BLOCK_RE = re.compile(r"%md\b.*?\bend\b", re.IGNORECASE | re.DOTALL)

# ORCA runs a docking or a solvation from its block alone, exactly as from the ``!`` keyword.
# A ``%docker`` block is also how a solvation's own docking is tuned: ORCA 6.1.1 runs a
# solvation for a template carrying both blocks and reads ``%docker`` as its settings. So a
# ``%solvator`` block outranks a ``%docker`` block, and a run-kind keyword outranks both.
_DOCKER_BLOCK_RE = re.compile(r"%docker\b", re.IGNORECASE)
_SOLVATOR_BLOCK_RE = re.compile(r"%solvator\b", re.IGNORECASE)

# Masking preserves the original offsets for the input writer, including CRLF.
# A quoted filename can itself contain a hash, a PAL keyword or both.
_QUOTED_OR_COMMENT = re.compile(r'"[^"\r\n]*"?|#[^\r\n]*')
PAL_PATTERNS = (
    re.compile(r"\b(nprocs\s+)(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(PAL)(\d+)\b", re.IGNORECASE),
    re.compile(r"(^\s*PAL\s+)(\d+)\b", re.IGNORECASE | re.MULTILINE),
)

# ORCA's per-core memory declaration, in MB — qorca's grammar, which submits against real
# clusters with it. ``%maxcore`` takes no ``end``; the number is the whole block.
_MAXCORE_RE = re.compile(r"%maxcore\s+(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class OrcaInputInfo:
    """Facts read from an ORCA input template in one pass.

    ``operation`` is the parser key (see :mod:`chemrefine.engines.orca.output`); ``is_ts``
    marks a run that optimises a transition state — ``OptTS``, ``ScanTS``, ``NEB-TS`` —
    (drives the NMS ``ts`` target); ``has_freq`` marks a frequency calc, requested by a
    ``…Freq`` keyword or by a ``%freq`` block that switches a Hessian on (gates NMS);
    ``has_extopt`` marks a template whose energies and gradients come from an external
    program (``ExtOpt`` on the ``!`` line, its only spelling — ORCA 6.1.1 manual §4.1.10);
    ``pal`` is the declared core count (``1`` if none); ``maxcore`` is the declared
    per-core memory in MB (``None`` if the template names none — absence means "the
    header's memory policy stands", so it is not defaulted).
    """

    operation: str
    is_ts: bool
    has_freq: bool
    has_extopt: bool
    pal: int
    maxcore: int | None = None


def _strip_orca_comments(text: str) -> str:
    """Drop ORCA ``#`` comments — everything from the first *unquoted* ``#`` on each line.

    The quote tracking is not pedantry: templates name auxiliary files in double quotes
    (``%DOCKER GUEST "lig#3.xyz"``), and cutting the line at that ``#`` truncates it
    silently. Whatever follows — an ``Opt`` or ``Freq`` keyword on the same line, the ``end``
    of a ``%geom … Scan`` block — vanishes from the keyword surface, so the step is
    classified with the wrong parser or refused NMS for a reason that is not true: a failure
    that reads as a chemistry problem, caused by a character in a filename.
    """
    lines = []
    for raw in text.splitlines():
        in_quotes = False
        cut = len(raw)
        for index, char in enumerate(raw):
            if char == '"':
                in_quotes = not in_quotes
            elif char == "#" and not in_quotes:
                cut = index
                break
        lines.append(raw[:cut])
    return "\n".join(lines)


def pal_declarations(text: str) -> list[tuple[int, int, int]]:
    """Return each rank count as (start, end, value) in original template order."""
    surface = _QUOTED_OR_COMMENT.sub(lambda m: " " * len(m[0]), text)
    return sorted(
        (m.start(2), m.end(2), int(m[2]))
        for pattern in PAL_PATTERNS
        for m in pattern.finditer(surface)
    )


def _read_pal(text: str) -> int:
    """Reserve enough ranks for any active declaration, regardless of their order."""
    return max((count for _, _, count in pal_declarations(text)), default=1)


def _has_geom_scan(decommented: str) -> bool:
    """Whether any ``%geom`` block's body declares a ``Scan`` — see :data:`_GEOM_BLOCK_RE`."""
    return any(_SCAN_TOKEN_RE.search(m.group(1)) for m in _GEOM_BLOCK_RE.finditer(decommented))


def _has_freq_block(decommented: str) -> bool:
    """Whether a ``%freq`` block switches a Hessian on — see :data:`_FREQ_BLOCK_RE`."""
    return any(_FREQ_SWITCH_RE.search(m.group(1)) for m in _FREQ_BLOCK_RE.finditer(decommented))


def _keywords(decommented: str) -> set[str]:
    """Read whole simple-input tokens from the comment-free template."""
    return {
        token
        for line in decommented.lower().splitlines()
        if line.lstrip().startswith("!")
        for token in line.lstrip().lstrip("!").split()
    }


@dataclass(frozen=True)
class AssemblySettings:
    """One opt-in assembly request, before resolving any auxiliary files.

    The path retains the template's spelling. For docking, charge and multiplicity
    describe the guest alone and remain absent when the template supplies neither.
    The count refers to guest or solvent copies, independent of the number of poses.
    The optional solvent is the lowercased ALPB name, even with a custom solvent file.
    """

    kind: str
    file: str | None
    charge: int | None
    multiplicity: int | None
    count: int
    solvent: str | None = None


# The ordinary inspector infers a parser even for mixed requests. Identity tracking
# accepts only blocks whose effects on the inventory and energy are understood.
_POSITIVE = r"[1-9][0-9]*"
_FILE = r'"[^"\n\x00]+"'
_TUNING = {"docklevel": "quick|normal|complete", "fixhost": "true|false", "nopt": _POSITIVE}
_ASSEMBLY_BLOCKS = {
    "%docker": {
        **_TUNING,
        "guest": _FILE,
        "guestcharge": r"[+-]?[0-9]+",
        "guestmult": _POSITIVE,
        "nrepeatguest": "1",
        "cumulative": "false",
    },
    "%solvator": {
        "nsolv": _POSITIVE,
        "solventfile": _FILE,
        "clustermode": "docking",
        "fixsolute": "true",
    },
    "%pal": {"nprocs": _POSITIVE},
    "%output": {"jsonpropfile": "true|false"},
}
_ASSEMBLY_KEYWORDS = {
    "method": r"xtb2?|gfn2-xtb",
    "solvent": r"alpb\([a-z0-9][a-z0-9_-]*\)",
    "parallel": rf"pal{_POSITIVE}",
    "operation": "docker|solvator",
}


def flat_fields(
    text: str, allowed_keywords: dict[str, str], allowed_blocks: dict[str, dict[str, str]]
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Consume the entire flat request, keeping quoted paths and detecting duplicates."""
    keywords: dict[str, str] = {}
    blocks: dict[str, dict[str, str]] = {}
    text = _strip_orca_comments(text)
    tokens = iter(re.findall(r'(?m)^[ \t]*![^\n]*|"[^"\n]*"(?=\s|$)|\S+', text))
    for token in tokens:
        name = token.strip().lower()
        if name.startswith("!"):
            for word in name[1:].split():
                key = next((k for k, p in allowed_keywords.items() if re.fullmatch(p, word)), None)
                if key is None or key in keywords:
                    raise ValueError(f"Unsupported or duplicate ORCA keyword {word}")
                keywords[key] = word
            continue
        if name in blocks:
            raise ValueError(f"Repeated ORCA block {name}")
        block: dict[str, str] = {}
        blocks[name] = block
        if name == "%maxcore":
            if not re.fullmatch(_POSITIVE, next(tokens, "")):
                raise ValueError("Expected a positive ORCA %maxcore value")
            continue
        if name not in allowed_blocks:
            raise ValueError(f"Unsupported ORCA directive {name}")
        while (key := next(tokens, "").lower()) != "end":
            if key not in allowed_blocks[name] or key in block:
                raise ValueError(f"Unknown, repeated or incomplete ORCA {name} setting {key!r}")
            value = next(tokens, "")
            if not re.fullmatch(allowed_blocks[name][key], value, re.IGNORECASE):
                raise ValueError(f"Unsupported ORCA {name} value for {key}: {value!r}")
            block[key] = value
        if not block:
            raise ValueError(f"Empty ORCA block {name}")
    return keywords, blocks


def assembly_settings(template_text: str) -> AssemblySettings | None:
    """Validate one independent DOCKER guest or one docking-mode SOLVATOR species.

    A non-assembly template falls through to the existing scientific classifier.
    A custom solvent file may coexist with ALPB, which then describes the continuum.
    """
    text = _strip_orca_comments(template_text)
    directives = re.sub(r'"[^"\n]*"', '""', text)
    if not (
        _DOCKER_BLOCK_RE.search(directives)
        or _SOLVATOR_BLOCK_RE.search(directives)
        or _keywords(directives).intersection({"docker", "solvator"})
    ):
        return None
    keywords, blocks = flat_fields(text, _ASSEMBLY_KEYWORDS, _ASSEMBLY_BLOCKS)
    kind = "solvator" if "%solvator" in blocks else "docker"
    if "method" not in keywords or keywords.get("operation", kind) != kind:
        raise ValueError("Expected a single ORCA xTB DOCKER or SOLVATOR request")
    if "parallel" in keywords and "%pal" in blocks:
        raise ValueError("Repeated ORCA assembly parallelism declaration")
    solvent = keywords["solvent"][5:-1] if "solvent" in keywords else None
    dock = blocks.get("%docker", {})
    if kind == "docker":
        guest = dock.get("guest", "")[1:-1]
        if not guest.strip():
            raise ValueError("DOCKER requires one quoted GUEST file")
        return AssemblySettings(
            kind,
            guest,
            int(dock["guestcharge"]) if "guestcharge" in dock else None,
            int(dock["guestmult"]) if "guestmult" in dock else None,
            1,
            solvent,
        )
    if dock.keys() - _TUNING.keys() or dock.get("fixhost", "true").lower() != "true":
        raise ValueError("SOLVATOR permits DOCKER tuning only, with a fixed solute")
    solvate = blocks["%solvator"]
    if "nsolv" not in solvate:
        raise ValueError("SOLVATOR requires an explicit positive NSOLV count")
    file = solvate["solventfile"][1:-1] if "solventfile" in solvate else None
    if (file is None and solvent is None) or (file is not None and not file.strip()):
        raise ValueError("SOLVATOR requires ALPB(solvent) or a quoted SOLVENTFILE")
    return AssemblySettings(kind, file, None, None, int(solvate["nsolv"]), solvent)


@dataclass(frozen=True)
class BandSettings:
    """One double-ended request with an explicit product geometry."""

    kind: str
    file: str
    nimages: int | None


def band_settings(template_text: str) -> BandSettings:
    """Read a fixed-end GFN2-xTB NEB, climbing image or saddle refinement request."""
    words, blocks = flat_fields(
        _strip_orca_comments(template_text),
        {
            "method": _ASSEMBLY_KEYWORDS["method"],
            "operation": "neb|neb-ci|neb-ts",
            "parallel": _ASSEMBLY_KEYWORDS["parallel"],
        },
        {
            "%neb": {"neb_end_xyzfile": _FILE, "nimages": _POSITIVE},
            "%pal": _ASSEMBLY_BLOCKS["%pal"],
            "%output": {"jsonpropfile": "true"},
        },
    )
    band = blocks.get("%neb", {})
    product = band.get("neb_end_xyzfile", "")[1:-1]
    if (
        not product.strip()
        or not {"method", "operation"} <= words.keys()
        or ("parallel" in words and "%pal" in blocks)
    ):
        raise ValueError("Expected one GFN2-xTB band with a quoted NEB_End_XYZFile")
    return BandSettings(
        words["operation"], product, int(band["nimages"]) if "nimages" in band else None
    )


def path_kind(template_text: str) -> str | None:
    """Distinguish native path products from a single-point fallback or an NMS job."""
    info = inspect_template(template_text)
    text = _strip_orca_comments(template_text)
    words = _keywords(text)
    if info.operation in {"pes", "irc"}:
        return info.operation
    if info.operation == "neb" or "neb-ts" in words:
        return band_settings(template_text).kind
    if "scants" in words:
        return "scants"
    if "optts" not in words:
        return None
    if (
        info.operation != "opt_sp"
        or info.has_extopt
        or words & {"numfreq", "anfreq", "numgrad", "bohrs", "engrad", "sp", "opt", "nms"}
        or (any("xtb" in w for w in words) and not uses_xtb(text))
        or re.search(
            r"(?im)^\s*(?:\$|\*|%(?!geom\b|pal\b|maxcore\b|output\b))"
            r"|\b(?:inhess|hessname|constraints|modify_internal|hybrid_hess|scan)\b",
            text,
        )
    ):
        raise ValueError("Expected one native OptTS with no external Hessian")
    return "optts"


def uses_xtb(template_text: str) -> bool:
    """Identify a supported native GFN2-xTB method in simple input."""
    return bool(_keywords(_strip_orca_comments(template_text)) & {"xtb", "xtb2", "gfn2-xtb"})


def sampling_kind(template_text: str) -> str | None:
    """Admit one default GOAT search or one native frequency calculation.

    Exclude additional coordinate sources, reactive searches and alternative
    Hessians. Bare xTB Freq lacks a printed input geometry to bind to the modes.
    """
    text = _strip_orca_comments(template_text)
    info = inspect_template(template_text)
    if info.operation == "goat":
        fields, blocks = flat_fields(
            text,
            {
                "method": _ASSEMBLY_KEYWORDS["method"],
                "operation": "goat",
                "parallel": _ASSEMBLY_KEYWORDS["parallel"],
            },
            {
                "%pal": _ASSEMBLY_BLOCKS["%pal"],
                "%output": _ASSEMBLY_BLOCKS["%output"],
                "%goat": {
                    "maxen": r"[0-9]+(?:\.[0-9]+)?",
                    "minglobaliter": _POSITIVE,
                    "maxglobaliter": _POSITIVE,
                    "nworkers": _POSITIVE,
                    "templist": r"[0-9]+(?:\.[0-9]+)?",
                    "randomseed": "true|false",
                },
            },
        )
        if "method" not in fields or ("parallel" in fields and "%pal" in blocks):
            raise ValueError("Expected one default GOAT calculation with GFN2-xTB")
        return "goat"
    if not info.has_freq:
        return None
    words = _keywords(text)
    if (
        "freq" not in words
        or info.operation not in {"sp", "opt_sp"}
        or info.has_extopt
        or words.intersection({"engrad", "numfreq", "anfreq", "bohrs", "numgrad", "nms"})
        or (info.is_ts and "optts" not in words)
        or (any("xtb" in w for w in words) and (not uses_xtb(text) or info.operation == "sp"))
        or re.search(
            r"(?im)^\s*(?:\$|\*|%(?!pal\b|maxcore\b|geom\b|output\b))|\b(?:inhess|hessname)\b", text
        )
    ):
        raise ValueError("Unsupported native ORCA Freq request for normal-mode sampling")
    return "frequencies"


def is_single_gradient(template_text: str) -> bool:
    """Recognize a plain analytic EnGrad request with one generated geometry."""
    info = inspect_template(template_text)
    text = _strip_orca_comments(template_text)
    return (
        info.operation == "sp"
        and not info.has_freq
        and not info.has_extopt
        and "engrad" in _keywords(text)
        and not re.search(r"(?im)^\s*(?:\$|\*|%coords\b|%compound\b)", text)
    )


def scientific_kind(template_text: str) -> str:
    """Classify an opt-in native SP, EnGrad or single geometry optimization.

    The ordinary parser selection intentionally treats unrecognized requests as
    single points. That fallback alone cannot establish a scientific handoff.
    Reject known incompatible routes here and require the corresponding native
    calculation banner, state and complete SCF evidence when reading the result.
    """
    info = inspect_template(template_text)
    text = _strip_orca_comments(template_text)
    keywords = _keywords(text)
    # xTB output omits the explicit SCF multiplicity and convergence evidence.
    # A second job or another coordinate source breaks the link to the input XYZ.
    if (
        not keywords
        or info.operation not in {"sp", "opt_sp"}
        or info.has_freq
        or info.is_ts
        or info.has_extopt
        or any("xtb" in word for word in keywords)
        or keywords.intersection({"nms", "numgrad", "engradnum", "bohrs"})
        or re.search(r"(?im)^\s*(?:\$|\*|%(?:coords|compound|neb|irc|nms)\b)", text)
        or (info.operation == "opt_sp" and keywords.intersection({"sp", "engrad"}))
    ):
        raise ValueError("Unsupported ORCA request. Use a single native SP, EnGrad or Opt")
    if info.operation == "opt_sp":
        return "opt"
    return "engrad" if "engrad" in keywords else "sp"


def inspect_template(template_text: str) -> OrcaInputInfo:
    """Infer run type + PAL from an ORCA template's text.

    Ensemble runs are simple keywords (``! GOAT`` and its ``GOAT-…`` variants, ``! DOCKER``,
    ``! SOLVATOR``) or the ``%docker`` / ``%solvator`` block ORCA accepts in their place (a
    keyword wins over a block, and ``%solvator`` over ``%docker`` — see
    :data:`_DOCKER_BLOCK_RE`); a relaxed scan is a ``%geom … Scan … end`` block; a reaction
    path (``! IRC``), a band of images (``! NEB…``) and a trajectory (a ``%md … end`` block)
    are named for what they are (``irc`` / ``neb`` / ``md``); an ``Opt`` (or ``OptTS``) is an
    optimization (``opt_sp``); anything else — including a bare single point or a
    frequency-only job — parses from the ``.out`` like ``sp``. The product decides: a
    many-geometry kind wins over an optimisation keyword beside it, because the
    optimisation is then one stage of it (``! OptTS Freq IRC`` refines a saddle and walks
    the path), and a run that ends in a TS optimisation is that optimisation
    (:data:`_TS_RUN_TOKEN_RE`) — its scan or band is the stage before, so a ``ScanTS``
    template's ``Scan`` block names no scan of its own, while an ``IRC`` beside it is still
    the path after. A TS run and any ``…Freq`` are flagged regardless. Comments are
    ignored and matching is case-insensitive. The text is the one
    the engine read (:func:`chemrefine.ids.require_template`), which refused a template that
    is not UTF-8 text before it reached here.
    """
    decommented = _strip_orca_comments(template_text)
    # The keyword surface is the set of ``!`` simple-input lines (comments removed),
    # split into whole tokens. Matching substrings against the joined line instead
    # would let any future ORCA keyword that merely *contains* "opt" or "freq" — or a
    # basis-set or functional name that does — silently pick the wrong parser, and via
    # the NMS frequency gate, reject or admit a step for the wrong reason.
    keywords = _keywords(decommented)
    ts_run = any(_TS_RUN_TOKEN_RE.fullmatch(token) for token in keywords)
    if any(_GOAT_TOKEN_RE.fullmatch(token) for token in keywords):
        operation = "goat"
    elif "docker" in keywords:
        operation = "docker"
    elif "solvator" in keywords or _SOLVATOR_BLOCK_RE.search(decommented):
        operation = "solvator"
    elif _DOCKER_BLOCK_RE.search(decommented):
        operation = "docker"
    elif not ts_run and _has_geom_scan(decommented):
        operation = "pes"
    elif "irc" in keywords:
        operation = "irc"
    elif ts_run:
        operation = "opt_sp"
    elif any(_NEB_TOKEN_RE.fullmatch(token) for token in keywords):
        operation = "neb"
    elif "md" in keywords or _MD_BLOCK_RE.search(decommented):
        operation = "md"
    elif any(_OPT_TOKEN_RE.fullmatch(token) for token in keywords):
        operation = "opt_sp"
    else:
        operation = "sp"  # ORCA's own fallback: a single point
    maxcore = _MAXCORE_RE.search(decommented)
    return OrcaInputInfo(
        operation=operation,
        is_ts="optts" in keywords or ts_run,
        has_freq=any(_FREQ_TOKEN_RE.fullmatch(token) for token in keywords)
        or _has_freq_block(decommented),
        has_extopt="extopt" in keywords,
        pal=_read_pal(template_text),
        maxcore=int(maxcore.group(1)) if maxcore else None,
    )


def role_intent(text: str) -> str:
    """Keep saddle requests, bands, gradients and frequency-only jobs distinct."""
    info = inspect_template(text)
    if info.operation == "opt_sp" and info.is_ts:
        words = _keywords(_strip_orca_comments(text))
        if "scants" in words:
            return "T14"
        return "T15" if any(_TS_RUN_TOKEN_RE.fullmatch(word) for word in words) else "T13"
    if is_single_gradient(text):
        return "T09"
    if info.operation == "sp" and info.has_freq:
        return "T20"
    return info.operation
