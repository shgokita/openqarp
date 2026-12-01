"""Run finite-shot sampling and expectation estimation in separate SSE jobs."""

import qarpx as qx
from qarp.algorithms import PauliAveraging, Sampler
from qarp.blocks import SimpleBlock
from qarp.engines import OqtopusEngine


def main():
    ket = SimpleBlock(1, name="ry")
    ket.ry(0, qx.Param.symbol("theta"))
    ket.build()
    engine = OqtopusEngine("qulacs", execution="sse", n_shots=4000)
    sampler = Sampler(ket=ket)
    estimator = PauliAveraging(ket=ket, operator=qx.QubitOperator("Z0"))
    engine.build([sampler, estimator])
    distribution, expectation = engine.run({"theta": 0.7})
    print("distribution:", distribution)
    print("expectation:", expectation)


if __name__ == "__main__":
    main()
