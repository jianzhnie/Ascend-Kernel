"""Ascend-accelerated routing operators."""

from ascendkernel.core.ops import routing
from ascendkernel.core.runtime import bind
from ascendkernel.tilelang.runtime import program

route_two = bind(routing.route_two, program)
expert_load = bind(routing.expert_load, program)
permute_tokens = bind(routing.permute_tokens, program)
combine_tokens = bind(routing.combine_tokens, program)
expert_ffn = bind(routing.expert_ffn, program)
topk_topp = bind(routing.topk_topp, program)
