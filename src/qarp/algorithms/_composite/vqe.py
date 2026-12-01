from typing import Optional, Sequence, Union

import numpy as np

from qarp.operators import QubitOperator

from ...blocks import AnyBlock, QarpBlock
from ...engines import Engine
from ...optimizers import Optimizer, ScipyOptimizer
from .._primitives import PrimitiveAlgorithm, StateVector
from .vqa import VQA


class VQE(VQA):
    def __init__(
        self,
        operator: Union[QubitOperator, AnyBlock],
        ket: QarpBlock,
        initial_parameters: Optional[Union[Sequence[float], np.typing.NDArray[np.float64]]] = None,
        gradient: Union[bool, str] = False,
        optimizer: Optional[Optimizer] = None,
        verbose: bool = False,
        primitive: Optional[PrimitiveAlgorithm] = None,
        engine: Optional[Engine] = None,
        save_energy_history: bool = False,
    ):
        """Variational Quantum Eigensolver (VQE) for finding ground state energies.

        VQE is a hybrid quantum-classical algorithm that finds the ground state energy of a Hamiltonian
        by optimizing a parameterized quantum circuit (ansatz). The algorithm prepares trial states on
        quantum hardware, measures the energy expectation value, and uses classical optimization to update
        circuit parameters iteratively until convergence. VQE is particularly suited for near-term quantum
        devices and serves as a foundational technique for quantum chemistry and materials science applications.

        Args:
            operator: The Hamiltonian operator or Block whose ground state energy is minimized.
            ket: Parameterized quantum state block (ansatz).
            initial_parameters: Starting parameters for optimization. If None, initialized randomly.
            gradient: ``True`` for the engine's default analytic gradient, ``False``
                for none, or a method name accepted by ``Engine.run_gradient``.
            optimizer: Classical optimizer for parameter updates (defaults to Scipy's conjugate gradient).
            verbose: Whether to print progress information during optimization.
            primitive: Algorithm for computing expectation values.
            engine: Execution engine for running quantum circuits.
            save_energy_history: Whether to record the per-iteration energy in
                ``energy_history`` during ``run()``.  Independent of ``verbose``.
        """

        if optimizer is None:
            optimizer = ScipyOptimizer("CG")
        if primitive is None:
            primitive = StateVector()
        super().__init__(
            operator=operator,
            ket=ket,
            name="VQE",
            initial_parameters=initial_parameters,
            gradient=gradient,
            optimizer=optimizer,
            verbose=verbose,
            primitive=primitive,
            engine=engine,
            save_energy_history=save_energy_history,
        )

    def build(self):
        if getattr(self.engine, "execution", None) != "sse":
            return super().build()
        from ...errors import CapabilityError
        from ._sse_vqe import encode_vqe

        if type(self) is not VQE:
            raise CapabilityError("SSE execution currently supports VQE only")
        encode_vqe(self)
        self._sse_built = True
        return self

    def run(self):
        if getattr(self.engine, "execution", None) != "sse":
            return super().run()
        from scipy.optimize import OptimizeResult

        from ._sse_vqe import encode_vqe, make_sse_program

        if not getattr(self, "_sse_built", False):
            raise RuntimeError("SSE VQE is not built; call build() first")
        payload = encode_vqe(self)
        device_info = dict(self.engine._device_info)
        device_info["device_id"] = self.engine._device_id
        payload.update(
            {
                "device_id": self.engine._device_id,
                "device_info": device_info,
                "engine_shots": self.engine._n_shots,
                "timeout": self.engine._timeout,
                "job_name": self.engine._job_name,
                "mitigation_info": self.engine._mitigation_info,
            }
        )
        self.sse_job_id, result = self.engine._run_sse_program(make_sse_program(payload))
        if result.get("version") != 1 or not isinstance(result.get("optimizer_result"), dict):
            raise RuntimeError("SSE VQE returned an invalid result")
        restored = {}
        for key, value in result["optimizer_result"].items():
            if isinstance(value, dict) and set(value) == {"__qarp_array__"}:
                value = np.asarray(value["__qarp_array__"])
            restored[key] = value
        if "x" not in restored or "fun" not in restored or "energy_history" not in result:
            raise RuntimeError("SSE VQE returned an incomplete result")
        restored["x"] = np.asarray(restored["x"], dtype=float)
        self.energy_history = result["energy_history"]
        self.result = OptimizeResult(restored)
        self.final_block = self.ket.set_symbols(self.ket.parameter_map(self.result.x))
        return self.result.fun, self.result.x
