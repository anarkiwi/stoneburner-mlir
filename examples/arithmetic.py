"""Measure constant folding with MLIR 19."""

from subprocess import check_output

from stoneburner import digest

from stoneburner_mlir import Rejected, Study, pipelines

MODULE = """module {
  func.func @addition() -> i32 {
    %x = arith.constant 21 : i32
    %twice = arith.addi %x, %x : i32
    return %twice : i32
  }
}"""


def evaluate(text):
    """Execute the optimized function with the MLIR CPU runner."""
    ir = check_output(
        ["mlir-opt-19", f"--pass-pipeline={text}"], input=MODULE, text=True, timeout=10
    )
    lowered = check_output(
        ["mlir-opt-19", "--convert-arith-to-llvm", "--convert-func-to-llvm"],
        input=ir,
        text=True,
        timeout=10,
    )
    output = check_output(
        ["mlir-cpu-runner-19", "-e", "addition", "-entry-point-result=i32"],
        input=lowered,
        text=True,
        timeout=10,
    )
    if output.strip() != "42":
        raise Rejected(f"expected 42, got {output}")
    return {"addition": {"adds": {"constant": ir.count("arith.addi")}}}


if __name__ == "__main__":
    context = {
        "module": digest(MODULE.encode()),
        "toolchain": check_output(["mlir-opt-19", "--version"], text=True),
        "oracle": "i32-add-v1",
    }
    study = Study("arithmetic", {"adds": "min"}, {"addition": ["constant"]}, context, 6)
    report = study.run(
        "out/arithmetic", (), pipelines(["canonicalize", "cse"], 2), evaluate
    )
    print(report["recommended"])
