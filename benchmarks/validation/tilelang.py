"""Bind the paired LLM cases to the tilelang device implementation."""

from functools import partial

from ascendkernel.tilelang import gemm
from ascendkernel.tilelang.runtime import program
from benchmarks.validation import llm

candidates = partial(llm.candidates, program=program, gemm=gemm)
