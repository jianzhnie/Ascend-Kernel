"""Bind the paired LLM cases to the ascendc device implementation."""

from functools import partial

from ascendkernel.ascendc import gemm
from ascendkernel.ascendc.runtime import program
from benchmarks.validation import llm

candidates = partial(llm.candidates, program=program, gemm=gemm)
