"""Encode supported sampling primitives for execution in an SSE job."""

import inspect
import json

import qarpx as qx

from ..._sampling_distribution import SamplingDistribution
from ...engines._engine import _substituted
from ...engines._oqtopus._transport import SseOqtopusTransport, _status_name
from ...errors import CapabilityError
from ...operators import FullyCommuting, QubitWiseCommuting
from .pauli_averaging import PauliAveraging
from .sampler import Sampler


def snapshot_sse_primitive(primitive):
    if type(primitive) not in (Sampler, PauliAveraging):
        return None
    commands = primitive.ket.flatten() if primitive.compiled else []
    snapshot: dict[str, object] = {
        "kind": type(primitive).__name__,
        "ket_qasm": qx.QASM3Emitter().emit(commands, primitive.ket.n_qubits, "qarp_sse"),
    }
    if type(primitive) is PauliAveraging:
        if type(primitive.grouping) not in (FullyCommuting, QubitWiseCommuting):
            raise CapabilityError("SSE PauliAveraging requires a built-in grouping strategy")
        terms = []
        for term, coefficient in primitive.operator.terms.items():
            coefficient = complex(coefficient)
            if coefficient.imag != 0:
                raise CapabilityError("SSE PauliAveraging requires real operator coefficients")
            terms.append(
                {
                    "pauli": [[int(qubit), str(pauli)] for qubit, pauli in term],
                    "coefficient": coefficient.real,
                }
            )
        snapshot["terms"] = terms
        snapshot["grouping"] = type(primitive.grouping).__name__
    return snapshot


def run_sse_primitive(primitive, engine, params):
    snapshot = engine._sse_snapshots.get(id(primitive))
    if snapshot is None:
        raise CapabilityError("SSE execution does not support this primitive")
    free_symbols = sorted(
        {
            str(symbol)
            for commands in _substituted(primitive.compiled, params)
            for command in commands
            if command.is_parametric()
            for parameter in command.params
            for symbol in parameter.free_symbols()
        }
    )
    if free_symbols:
        raise ValueError(f"SSE primitive circuits still carry free symbols {free_symbols}")
    bound = {key: value for circuit in primitive.compiled for key, value in circuit.bound}
    device_info = dict(engine._device_info)
    device_info["device_id"] = engine._device_id
    payload = {
        **snapshot,
        "version": 1,
        "params": {**bound, **params},
        "device_id": engine._device_id,
        "device_info": device_info,
        "engine_shots": engine._n_shots,
        "primitive_shots": primitive.n_shots,
        "timeout": engine._timeout,
        "job_name": engine._job_name,
        "mitigation_info": engine._mitigation_info,
    }
    if type(primitive) is Sampler:
        payload["measured_qubits"] = primitive.measured_qubits
    try:
        encoded = json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CapabilityError("SSE primitive inputs must be JSON serializable") from exc
    program = "\n".join(
        [
            "from __future__ import annotations",
            "import copy, json, time",
            "from typing import Mapping",
            "from qarp.engines._oqtopus._transport import RemoteOqtopusTransport",
            inspect.getsource(_status_name),
            inspect.getsource(SseOqtopusTransport),
            inspect.getsource(_run_sse_primitive),
            f"_sse_payload = {encoded!r}",
            "_run_sse_primitive(json.loads(_sse_payload), SseOqtopusTransport)",
        ]
    )
    engine.sse_job_id, result = engine._run_sse_program(program, name=payload["kind"])
    if result.get("version") != 1:
        raise RuntimeError("SSE primitive returned an invalid result")
    if type(primitive) is PauliAveraging:
        if result.get("kind") != "scalar" or not isinstance(result.get("value"), (int, float)):
            raise RuntimeError("SSE primitive returned an invalid result")
        primitive.result = float(result["value"])
        return primitive.result
    if result.get("kind") != "distribution":
        raise RuntimeError("SSE primitive returned an invalid result")
    distribution = SamplingDistribution(
        result["outcomes"],
        result["probabilities"],
        result["n_bits_measured"],
        n_shots=result["n_shots"],
    )
    primitive.result = distribution
    return distribution


def _run_sse_primitive(payload, transport_cls):
    import json

    from qarp._sampling_distribution import SamplingDistribution
    from qarp.algorithms import PauliAveraging, Sampler
    from qarp.blocks import SimpleBlock
    from qarp.engines import OqtopusEngine
    from qarp.operators import FullyCommuting, QubitOperator, QubitWiseCommuting

    if payload["version"] != 1:
        raise ValueError("unsupported SSE primitive payload version")
    ket = SimpleBlock.from_qasm3(payload["ket_qasm"])
    primitive: Sampler | PauliAveraging
    if payload["kind"] == "Sampler":
        primitive = Sampler(
            ket=ket,
            n_shots=payload["primitive_shots"],
            measured_qubits=payload["measured_qubits"],
        )
    elif payload["kind"] == "PauliAveraging":
        operator = QubitOperator()
        for term in payload["terms"]:
            pauli = " ".join(f"{name}{qubit}" for qubit, name in term["pauli"])
            operator += QubitOperator(pauli, term["coefficient"])
        grouping = {"FullyCommuting": FullyCommuting, "QubitWiseCommuting": QubitWiseCommuting}
        primitive = PauliAveraging(
            ket=ket,
            operator=operator,
            n_shots=payload["primitive_shots"],
            grouping=grouping[payload["grouping"]](),
        )
    else:
        raise ValueError("unsupported SSE primitive")
    engine = OqtopusEngine(
        payload["device_id"],
        transport=transport_cls(payload["device_info"]),
        n_shots=payload["engine_shots"],
        timeout=payload["timeout"],
        job_name=payload["job_name"],
        mitigation_info=payload["mitigation_info"],
    )
    engine.build([primitive])
    value = engine.run(payload["params"])[0]
    if payload["kind"] == "Sampler":
        if not isinstance(value, SamplingDistribution):
            raise TypeError("SSE Sampler returned an invalid result")
        result = {
            "version": 1,
            "kind": "distribution",
            "outcomes": value.outcomes.tolist(),
            "probabilities": value.probabilities.tolist(),
            "n_bits_measured": value.n_bits_measured,
            "n_shots": value.n_shots,
        }
    else:
        if not isinstance(value, (int, float)):
            raise TypeError("SSE PauliAveraging returned an invalid result")
        result = {"version": 1, "kind": "scalar", "value": float(value)}
    print("__QARP_SSE_PRIMITIVE_RESULT__" + json.dumps(result, allow_nan=False))
