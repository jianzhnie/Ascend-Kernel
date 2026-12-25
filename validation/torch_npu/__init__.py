"""Paired PyTorch and native Ascend workloads."""

from validation.torch_npu.pairs import Pair, check_pair, local_pairs

__all__ = ["Pair", "check_pair", "local_pairs"]
