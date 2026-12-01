"""Encode supported VQE inputs for execution in an OQTOPUS SSE job."""

import inspect
import json

from ...errors import CapabilityError
from ...operators import FullyCommuting, QubitOperator
from ...optimizers import ScipyOptimizer
from .._primitives import PauliAveraging


def encode_vqe(vqe):
    """Return a JSON-compatible description of a supported VQE."""
    if type(vqe.primitive) is not PauliAveraging:
        raise CapabilityError("SSE VQE requires PauliAveraging")
    if type(vqe.primitive.grouping) is not FullyCommuting:
        raise CapabilityError("SSE VQE requires the default Pauli grouping")
    if not isinstance(vqe.operator, QubitOperator):
        raise CapabilityError("SSE VQE requires a QubitOperator")
    if type(vqe.optimizer) is not ScipyOptimizer:
        raise CapabilityError("SSE VQE requires ScipyOptimizer")
    if vqe.optimizer.method not in ("COBYLA", "BFGS", "CG"):
        raise CapabilityError("SSE VQE supports COBYLA, BFGS, and CG optimizers")
    if vqe.gradient_method == "adjoint":
        raise CapabilityError("SSE VQE does not support the adjoint gradient")
    shots = vqe.primitive.n_shots
    if shots is not None and (isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0):
        raise CapabilityError("SSE VQE requires a positive integer primitive shot count")

    terms = []
    for term, coefficient in vqe.operator.terms.items():
        coefficient = complex(coefficient)
        if coefficient.imag != 0:
            raise CapabilityError("SSE VQE requires real operator coefficients")
        terms.append(
            {
                "pauli": [[int(qubit), str(pauli)] for qubit, pauli in term],
                "coefficient": coefficient.real,
            }
        )

    payload = {
        "version": 1,
        "ket_qasm": vqe.ket.to_qasm3(),
        "symbols": [str(symbol) for symbol in vqe.ket.symbols],
        "terms": terms,
        "initial_parameters": [float(value) for value in vqe.initial_parameters],
        "gradient": vqe.gradient_method or False,
        "optimizer_method": vqe.optimizer.method,
        "optimizer_options": vqe.optimizer.options,
        "primitive_shots": vqe.primitive.n_shots,
        "verbose": vqe.verbose,
        "save_energy_history": vqe.save_energy_history,
        "suppress_success_message": vqe.suppress_success_message,
    }
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CapabilityError("SSE VQE inputs must be JSON serializable") from exc
    return payload


def make_sse_program(payload):
    """Build a self-contained SSE program from validated VQE inputs."""
    from ...engines._oqtopus._transport import SseOqtopusTransport, _status_name

    encoded = json.dumps(payload, allow_nan=False)
    return "\n".join(
        [
            "from __future__ import annotations",
            "import copy, json, time",
            "from typing import Mapping",
            "from qarp.engines._oqtopus._transport import RemoteOqtopusTransport",
            inspect.getsource(_status_name),
            inspect.getsource(SseOqtopusTransport),
            inspect.getsource(_run_sse_vqe),
            f"_sse_payload = {encoded!r}",
            "_run_sse_vqe(json.loads(_sse_payload), SseOqtopusTransport)",
        ]
    )


def _run_sse_vqe(payload, transport_cls):
    import json

    import numpy as np

    from qarp.algorithms import VQE, PauliAveraging
    from qarp.blocks import SimpleBlock
    from qarp.engines import OqtopusEngine
    from qarp.operators import QubitOperator
    from qarp.optimizers import ScipyOptimizer

    if payload["version"] != 1:
        raise ValueError("unsupported SSE VQE payload version")
    ket = SimpleBlock.from_qasm3(payload["ket_qasm"])
    if [str(symbol) for symbol in ket.symbols] != payload["symbols"]:
        raise ValueError("SSE VQE circuit symbols do not match the payload")
    operator = QubitOperator()
    for term in payload["terms"]:
        pauli = " ".join(f"{name}{qubit}" for qubit, name in term["pauli"])
        operator += QubitOperator(pauli, term["coefficient"])
    engine = OqtopusEngine(
        payload["device_id"],
        transport=transport_cls(payload["device_info"]),
        n_shots=payload["engine_shots"],
        timeout=payload["timeout"],
        job_name=payload["job_name"],
        mitigation_info=payload["mitigation_info"],
    )
    vqe = VQE(
        operator=operator,
        ket=ket,
        initial_parameters=payload["initial_parameters"],
        gradient=payload["gradient"],
        optimizer=ScipyOptimizer(payload["optimizer_method"], options=payload["optimizer_options"]),
        primitive=PauliAveraging(n_shots=payload["primitive_shots"]),
        engine=engine,
        verbose=payload["verbose"],
        save_energy_history=payload["save_energy_history"],
    )
    vqe.suppress_success_message = payload["suppress_success_message"]
    vqe.build()
    vqe.run()
    optimizer_result = {}
    for name, value in vqe.result.items():
        if isinstance(value, np.ndarray):
            optimizer_result[name] = {"__qarp_array__": value.tolist()}
        elif isinstance(value, np.generic):
            optimizer_result[name] = value.item()
        else:
            optimizer_result[name] = value
    result = {
        "version": 1,
        "optimizer_result": optimizer_result,
        "energy_history": [float(value) for value in vqe.energy_history],
    }
    print("__QARP_SSE_VQE_RESULT__" + json.dumps(result, allow_nan=False))
