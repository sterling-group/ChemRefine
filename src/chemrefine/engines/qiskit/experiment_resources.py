"""Compatibility access to the analytical resource experiment adapters."""

from chemrefine.engines.qiskit.experiment_outputs import EXPERIMENTS as EXPERIMENTS
from chemrefine.engines.qiskit.experiment_outputs import ExperimentResult as ExperimentResult
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    FactorizedResourceExperimentOptions as FactorizedResourceExperimentOptions,
)
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    FactorizedResourceOptions as FactorizedResourceOptions,
)
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    estimate_factorized_resources as estimate_factorized_resources,
)
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    factorized_resource_experiment as factorized_resource_experiment,
)
from chemrefine.engines.qiskit.experiments.factorized_resources import (
    load_thc_factors as load_thc_factors,
)
from chemrefine.engines.qiskit.experiments.resources import (
    PauliResourceOptions as PauliResourceOptions,
)
from chemrefine.engines.qiskit.experiments.resources import (
    SurfaceCodeOptions as SurfaceCodeOptions,
)
from chemrefine.engines.qiskit.experiments.resources import (
    estimate_pauli_resources as estimate_pauli_resources,
)
from chemrefine.engines.qiskit.experiments.resources import (
    estimate_surface_code as estimate_surface_code,
)
from chemrefine.engines.qiskit.experiments.resources import (
    pauli_resource_experiment as pauli_resource_experiment,
)
from chemrefine.engines.qiskit.experiments.resources import (
    surface_code_resource_experiment as surface_code_resource_experiment,
)
