"""Host-only selection rules for prepared fused-MoE variants and W4A16 launches."""

import pytest
import torch

from b12x.moe.fused_moe._preparation import (
    _FusedMoeCapacityState,
    _W4A16PrimaryLaunches,
    variant_for,
)


class _Variant:
    def __init__(self, count):
        self.count = count

    def bind(self, **kwargs):
        return (self.count, kwargs)


def test_variant_for_preserves_exact_counts_and_reuses_prefill_capacity():
    variants = {count: _Variant(count) for count in (1, 2, 4, 8, 125, 128)}
    assert variant_for(variants, 4) is variants[4]
    assert variant_for(variants, 125) is variants[125]
    for count in (3, 11, 31, 126, 128):
        assert variant_for(variants, count) is variants[128]
    with pytest.raises(ValueError, match="exceeds prepared MoE capacity 128"):
        variant_for(variants, 129)


def test_capacity_state_binds_the_planned_variant_with_the_live_activations():
    variants = {count: _Variant(count) for count in (4, 128)}
    state = _FusedMoeCapacityState(variants)
    activations = torch.empty(11, 16)
    count, kwargs = state.bind(a=activations, topk_ids=None)
    assert count == 128
    assert kwargs["a"] is activations
    with pytest.raises(TypeError):
        state.bind(a=torch.empty(11))
    with pytest.raises(ValueError, match="exceeds prepared MoE capacity 128"):
        state.bind(a=torch.empty(129, 16))


def _launches(*, direct, route_pack, route_mode="auto"):
    return _W4A16PrimaryLaunches(
        tokens=8, route_mode=route_mode, packed="packed", packed_mapped="packed_mapped",
        direct="direct" if direct else None,
        direct_mapped="direct_mapped" if direct else None,
        topk_sum="topk_sum", mapped_topk_sum="mapped_topk_sum",
        route_pack=route_pack,
    )


@pytest.mark.parametrize("route_mode", ("auto", "direct"))
def test_w4a16_select_preserves_exact_direct_and_dynamic_packed_routes(route_mode):
    launches = _launches(direct=True, route_pack="route_pack", route_mode=route_mode)
    assert launches.select(
        tokens=8, route_ids_dtype=torch.int32, has_route_map=False, activation_amax=None,
    ) == ("direct", "topk_sum", None)
    assert launches.select(
        tokens=8, route_ids_dtype=torch.int64, has_route_map=False, activation_amax=None,
    ) == ("packed", "topk_sum", "route_pack")
    assert launches.select(
        tokens=3, route_ids_dtype=torch.int32, has_route_map=False, activation_amax=None,
    ) == ("packed", "topk_sum", "route_pack")
    assert launches.select(
        tokens=3, route_ids_dtype=torch.int64, has_route_map=True, activation_amax=None,
    ) == ("packed_mapped", "topk_sum", "route_pack")
    with pytest.raises(RuntimeError, match="requested=9, prepared=8"):
        launches.select(
            tokens=9, route_ids_dtype=torch.int32, has_route_map=False, activation_amax=None,
        )


def test_triton_route_planner_admits_up_to_512_routed_rows():
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeConfig,
        MoeDecodeQuery,
        validate_moe_decode_config,
    )
    from b12x.preparation import FrozenMapping

    assert _impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS == 512

    def query_with_routed_rows(routed_rows: int) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="nvfp4",
            quant_modes=("nvfp4",),
            source_format="nvfp4",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=512,
            hidden_size=2560,
            intermediate_size=640,
            top_k=10,
            num_tokens=max(1, routed_rows // 10),
            routed_rows=routed_rows,
            route_num_experts=512,
            route_logits_dtype="float32",
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=None,
            swiglu_limit=float("inf"),
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="interleaved",
            weight_layouts=("interleaved",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping({}),
        )

    triton_cfg = MoeDecodeConfig(
        backend="dynamic",
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
        route_planner="triton",
        max_active_clusters=24,
    )
    for rows in (10, 256, 400, 512):
        validate_moe_decode_config(query_with_routed_rows(rows), triton_cfg, None)
    with pytest.raises(ValueError, match="small NVFP4 SiLU workloads"):
        validate_moe_decode_config(query_with_routed_rows(513), triton_cfg, None)
