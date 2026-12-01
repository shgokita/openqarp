"""SSE-mode VQE tests using deterministic local sampling."""

import contextlib
import io
import json
import math
from unittest.mock import MagicMock

import pytest

import qarpx as qx
from qarp.algorithms import VQE, PauliAveraging, Sampler
from qarp.blocks import SimpleBlock
from qarp.engines import LocalOqtopusTransport, OqtopusEngine
from qarp.engines._oqtopus._transport import RemoteOqtopusTransport, SseOqtopusTransport
from qarp.errors import CapabilityError, RemoteJobError
from qarp.optimizers import ScipyOptimizer


class _LocalSseTransport(LocalOqtopusTransport):
    def __init__(self, n_qubits=1):
        super().__init__(n_qubits=n_qubits, seed=7)
        self.worker = None
        self.sse_submissions = 0

    def run_sse(self, *, program, device_id, name, timeout):
        self.sse_submissions += 1
        runner = "_run_sse_primitive" if "\n_run_sse_primitive(" in program else "_run_sse_vqe"
        declarations, invocation = program.rsplit(f"\n{runner}(", 1)
        namespace = {}
        exec(declarations, namespace)  # noqa: S102

        def make_transport(device_info):
            self.worker = LocalOqtopusTransport(device_info=device_info, seed=7)
            return self.worker

        namespace["SseOqtopusTransport"] = make_transport
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(runner + "(" + invocation, namespace)  # noqa: S102
        marker = (
            "__QARP_SSE_PRIMITIVE_RESULT__"
            if runner == "_run_sse_primitive"
            else "__QARP_SSE_VQE_RESULT__"
        )
        result = next(
            line[len(marker) :]
            for line in output.getvalue().splitlines()
            if line.startswith(marker)
        )
        return "sse-test", json.loads(result)


def _ket():
    ket = SimpleBlock(1, name="ry")
    ket.ry(0, qx.Param.symbol("theta"))
    ket.build()
    return ket


def test_sse_vqe_runs_optimizer_on_worker():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=4000)
    vqe = VQE(
        operator=qx.QubitOperator("Z0"),
        ket=_ket(),
        initial_parameters=[2.4],
        primitive=PauliAveraging(),
        optimizer=ScipyOptimizer("COBYLA", options={"maxiter": 15, "rhobeg": 0.4}),
        engine=engine,
        save_energy_history=True,
    )
    vqe.build()
    energy, parameters = vqe.run()
    assert energy < -0.95
    assert abs(parameters[0] - math.pi) < 0.2
    assert vqe.sse_job_id == "sse-test"
    assert vqe.optimal_parameters[next(iter(vqe.ket.symbols))] == parameters[0]
    assert vqe.get_final_state_block() is not None
    assert vqe.energy_history
    assert vqe.result.maxcv >= 0
    assert transport.sse_submissions == 1
    assert not [entry for entry in transport.log if entry["call"] == "submit"]
    assert len([entry for entry in transport.worker.log if entry["call"] == "submit"]) > 1


def test_sse_vqe_requires_build_and_supported_primitive():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    vqe = VQE(operator=qx.QubitOperator("Z0"), ket=_ket(), engine=engine)
    with pytest.raises(RuntimeError, match="call build"):
        vqe.run()
    with pytest.raises(CapabilityError, match="PauliAveraging"):
        vqe.build()
    assert transport.sse_submissions == 0


def test_sse_vqe_parameter_shift_gradient():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=4000)
    vqe = VQE(
        operator=qx.QubitOperator("Z0"),
        ket=_ket(),
        initial_parameters=[2.4],
        primitive=PauliAveraging(),
        gradient="parameter-shift",
        optimizer=ScipyOptimizer("BFGS", options={"maxiter": 10, "gtol": 0.1}),
        engine=engine,
    )
    vqe.build()
    energy, parameters = vqe.run()
    assert energy < -0.9
    assert abs(parameters[0] - math.pi) < 0.3
    assert vqe.result.jac.shape == (1,)
    assert vqe.result.hess_inv.shape == (1, 1)


def test_sse_vqe_preserves_multiple_named_parameters():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=10000)
    ket = SimpleBlock(1, name="two_angles")
    ket.ry(0, qx.Param.symbol("zeta"))
    ket.rz(0, qx.Param.symbol("alpha"))
    ket.build()
    vqe = VQE(
        operator=qx.QubitOperator("X0"),
        ket=ket,
        initial_parameters={"zeta": 0.6, "alpha": 1.2},
        primitive=PauliAveraging(),
        optimizer=ScipyOptimizer("BFGS", options={"maxiter": 0}),
        engine=engine,
    )
    vqe.build()
    energy, _ = vqe.run()
    assert abs(energy - math.sin(0.6) * math.cos(1.2)) < 0.04
    assert {str(symbol): value for symbol, value in vqe.optimal_parameters.items()} == {
        "zeta": 0.6,
        "alpha": 1.2,
    }


def test_sse_vqe_rejects_adjoint_before_submission():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    vqe = VQE(
        operator=qx.QubitOperator("Z0"),
        ket=_ket(),
        primitive=PauliAveraging(),
        gradient="adjoint",
        engine=engine,
    )
    with pytest.raises(CapabilityError, match="adjoint"):
        vqe.build()
    assert transport.sse_submissions == 0


def test_sse_vqe_rejects_exact_shots_before_submission():
    from qarp import EXACT

    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    vqe = VQE(
        operator=qx.QubitOperator("Z0"),
        ket=_ket(),
        primitive=PauliAveraging(n_shots=EXACT),
        engine=engine,
    )
    with pytest.raises(CapabilityError, match="positive integer"):
        vqe.build()
    assert transport.sse_submissions == 0


def test_sse_sampler_runs_on_worker():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    sampler = Sampler(ket=_ket())
    engine.build([sampler])
    distribution = engine.run({"theta": 0.0})[0]
    assert distribution[(0,)] == 1.0
    assert distribution.n_shots == 1000
    assert sampler.result == distribution
    assert transport.sse_submissions == 1
    assert not [entry for entry in transport.log if entry["call"] == "submit"]
    assert [entry for entry in transport.worker.log if entry["call"] == "submit"]


def test_sse_pauli_averaging_runs_on_worker():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=10000)
    operator = qx.QubitOperator("Z0", 0.7) + qx.QubitOperator("X0", -0.4)
    operator += qx.QubitOperator("", 0.2)
    primitive = PauliAveraging(ket=_ket(), operator=operator)
    engine.build([primitive])
    value = engine.run({"theta": 0.7})[0]
    assert abs(value - (0.7 * math.cos(0.7) - 0.4 * math.sin(0.7) + 0.2)) < 0.04
    assert primitive.result == value
    assert transport.sse_submissions == 1
    assert not [entry for entry in transport.log if entry["call"] == "submit"]
    assert len([entry for entry in transport.worker.log if entry["call"] == "submit"]) == 2


def test_sse_sampler_preserves_measured_qubit_order_and_shots():
    transport = _LocalSseTransport(n_qubits=2)
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=1000)
    ket = SimpleBlock(2, name="measured_order")
    ket.x(0)
    ket.build()
    primitive = Sampler(ket=ket, measured_qubits=[1, 0], n_shots=200)
    engine.build([primitive])
    distribution = engine.run()[0]
    assert distribution[(0, 1)] == 1.0
    assert distribution.n_shots == 200


def test_sse_sampler_preserves_build_time_binding():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    engine.build([Sampler(ket=_ket())], params={"theta": math.pi})
    assert engine.run()[0][(1,)] == 1.0


def test_sse_primitive_preserves_symbolic_angle_expressions():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=10000)
    ket = SimpleBlock(1, name="affine_angle")
    ket.ry(0, qx.Param.linear(2.0, "theta", 0.5))
    ket.build()
    primitive = PauliAveraging(ket=ket, operator=qx.QubitOperator("Z0"))
    engine.build([primitive])
    assert abs(engine.run({"theta": 0.4})[0] - math.cos(1.3)) < 0.04


def test_sse_sampler_uses_the_built_circuit_after_ket_replacement():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    ket = SimpleBlock(1, name="one")
    ket.x(0)
    ket.build()
    primitive = Sampler(ket=ket)
    engine.build([primitive])
    primitive.ket = SimpleBlock(1, name="zero")
    assert engine.run()[0][(1,)] == 1.0


def test_sse_sampler_respects_rebuild_setting():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    ket = SimpleBlock(1, name="one")
    ket.x(0)
    ket.build()
    primitive = Sampler(ket=ket)
    engine.build([primitive])
    replacement = SimpleBlock(1, name="zero")
    replacement.build()
    primitive.ket = replacement
    engine.build([primitive], rebuild=False)
    assert engine.run()[0][(1,)] == 1.0
    engine.build([primitive], rebuild=True)
    assert engine.run()[0][(0,)] == 1.0


def test_sse_pauli_uses_the_built_operator_after_replacement():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=10000)
    primitive = PauliAveraging(ket=_ket(), operator=qx.QubitOperator("Z0"))
    engine.build([primitive])
    primitive.operator = qx.QubitOperator("X0")
    assert abs(engine.run({"theta": 0.0})[0] - 1.0) < 0.05


def test_sse_primitive_rejects_unbound_symbols_before_submission():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    engine.build([Sampler(ket=_ket())])
    with pytest.raises(ValueError, match="theta"):
        engine.run()
    assert transport.sse_submissions == 0


def test_sse_primitive_rejects_unsupported_batch_before_submission():
    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    primitive = PauliAveraging(ket=_ket(), operator=qx.QubitOperator("Z0"))
    engine.build([primitive])
    with pytest.raises(CapabilityError, match="batch and gradient"):
        engine.batch_run([primitive], [{"theta": 0.7}])
    assert transport.sse_submissions == 0


def test_sse_pauli_averaging_supports_builtin_grouping_and_constant():
    from qarp.operators import QubitWiseCommuting

    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    primitive = PauliAveraging(
        ket=_ket(), operator=qx.QubitOperator("", 1.25), grouping=QubitWiseCommuting()
    )
    engine.build([primitive])
    assert engine.run()[0] == 1.25
    assert not [entry for entry in transport.worker.log if entry["call"] == "submit"]


def test_sse_pauli_averaging_with_qubitwise_grouping():
    from qarp.operators import QubitWiseCommuting

    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse", n_shots=10000)
    primitive = PauliAveraging(
        ket=_ket(),
        operator=qx.QubitOperator("Z0") + qx.QubitOperator("X0"),
        grouping=QubitWiseCommuting(),
    )
    engine.build([primitive])
    assert abs(engine.run({"theta": 0.7})[0] - math.cos(0.7) - math.sin(0.7)) < 0.04
    assert len([entry for entry in transport.worker.log if entry["call"] == "submit"]) == 2


def test_sse_primitive_rejects_custom_subclass_before_submission():
    class CustomSampler(Sampler):
        pass

    transport = _LocalSseTransport()
    engine = OqtopusEngine("local", transport=transport, execution="sse")
    engine.build([Sampler(ket=_ket()), CustomSampler(ket=_ket())])
    with pytest.raises(CapabilityError, match="does not support"):
        engine.run({"theta": 0.0})
    assert transport.sse_submissions == 0


def test_sse_transport_runs_and_cancels_queued_jobs(monkeypatch):
    monkeypatch.setattr(RemoteOqtopusTransport, "__init__", lambda self: None)
    transport = SseOqtopusTransport({"device_id": "local", "qubits": [{"id": 0}], "couplings": []})
    transport._spec_cls = MagicMock()
    transport._client = MagicMock()
    result = transport._client.run_sampling.return_value
    result.status = "succeeded"
    result.sampling = {"counts": {"0": 3, "1": 1}}
    result.message = None
    first = transport.submit(program="qasm", shots=4, device_id="local", name="first")
    second = transport.submit(program="qasm", shots=4, device_id="local", name="second")
    transport.cancel([second])
    assert transport.wait_all([first], timeout=10)[0]["counts"] == {"0": 3, "1": 1}
    assert transport._client.run_sampling.call_count == 1
    with pytest.raises(ValueError, match="Unknown"):
        transport.wait_all([second], timeout=10)


def test_sse_requires_published_topology():
    transport = object.__new__(RemoteOqtopusTransport)
    transport._client = MagicMock()
    transport._client.get_device.return_value.device_info = None
    transport._client.get_device.return_value.n_qubits = 2
    with pytest.raises(CapabilityError, match="published device topology"):
        OqtopusEngine("local", transport=transport, execution="sse")


def test_remote_sse_transport_checks_status_and_result():
    transport = object.__new__(RemoteOqtopusTransport)
    transport._spec_cls = MagicMock()
    transport._client = MagicMock()
    job = transport._client.run_sse.return_value
    job.job_id = "job-1"
    job.status = "succeeded"
    job.read_log_text.return_value = '__QARP_SSE_VQE_RESULT__{"fun": -1.0}'
    job_id, result = transport.run_sse(program="program", device_id="local", name="vqe", timeout=10)
    assert job_id == "job-1"
    assert result == {"fun": -1.0}
    job.read_log_text.return_value = '__QARP_SSE_PRIMITIVE_RESULT__{"kind": "distribution"}'
    _, result = transport.run_sse(program="program", device_id="local", name="sampler", timeout=10)
    assert result == {"kind": "distribution"}
    job.read_log_text.return_value = "no result"
    with pytest.raises(RuntimeError, match="missing"):
        transport.run_sse(program="program", device_id="local", name="vqe", timeout=10)
    job.status = "failed"
    job.message = "failure"
    with pytest.raises(RemoteJobError):
        transport.run_sse(program="program", device_id="local", name="vqe", timeout=10)
