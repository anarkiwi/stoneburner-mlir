"""Measure constant folding with MLIR 19."""

from functools import partial

from llvm_irbridge import Toolchain

from stoneburner import digest

from stoneburner_mlir import Rejected, Study, pipelines

MODULE = """module {
  func.func @addition() -> i32 {
    %x = arith.constant 21 : i32
    %twice = arith.addi %x, %x : i32
    return %twice : i32
  }
}"""


def evaluate(tools, text):
    """Execute the optimized function with the MLIR CPU runner."""
    ir = tools.run("mlir-opt", [f"--pass-pipeline={text}"], MODULE, timeout=10).stdout
    lowered = tools.run(
        "mlir-opt",
        ["--convert-arith-to-llvm", "--convert-func-to-llvm"],
        ir,
        timeout=10,
    ).stdout
    output = tools.run(
        "mlir-cpu-runner",
        ["-e", "addition", "-entry-point-result=i32"],
        lowered,
        timeout=10,
    ).stdout
    if output.strip() != "42":
        raise Rejected(f"expected 42, got {output}")
    return {"addition": {"adds": {"constant": ir.count("arith.addi")}}}


if __name__ == "__main__":
    compiler = Toolchain.resolve(["mlir-opt", "mlir-cpu-runner"], major=19)
    context = {
        "module": digest(MODULE.encode()),
        "toolchain": compiler.manifest()["fingerprint"],
        "oracle": "i32-add-v1",
    }
    study = Study("arithmetic", {"adds": "min"}, {"addition": ["constant"]}, context, 6)
    report = study.run(
        "out/arithmetic",
        (),
        pipelines(["canonicalize", "cse"], 2),
        partial(evaluate, compiler),
    )
    print(report["recommended"])
