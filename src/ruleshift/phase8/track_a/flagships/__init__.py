"""Phase 8 Track A Flagship Architectures (`DF-SDN v2+`, `BayesDelta-SR v2` + `ATCD-Head`, `SBRM-PEBF-CSTE`)."""

from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import (
    ATCDHeadState,
    ATCDLogitHead,
    BayesDeltaSRv2Layer,
    BayesDeltaSRv2State,
    clone_bayes_delta_state,
    count_bayes_delta_live_state_floats,
    rb_cusum_chunk_parallel,
)
from ruleshift.phase8.track_a.flagships.context_rope_gdn import (
    ContextRoPEGDNLayer,
    ContextRoPEGDNState,
    clone_context_rope_gdn_state,
    count_context_rope_gdn_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.df_sdn_v2 import (
    DFSDNv2Layer,
    DFSDNv2State,
    clone_df_sdn_state,
    count_df_sdn_live_state_floats,
    rb_cusum_chunk,
)
from ruleshift.phase8.track_a.flagships.lm import (
    FLAGSHIP_ARCHS,
    FlagshipATCDFinalBlock,
    FlagshipBlock,
    FlagshipModelConfig,
    FlagshipSequenceLM,
    build_flagship_model,
    clip_track_a_gradients,
    clone_flagship_state_tree,
    count_flagship_live_state_floats,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.flagships.minimal_fw_moe import (
    CleanGDNLayer,
    MinimalFastWeightMoELayer,
    MinimalFWMoEState,
    clone_minimal_fw_moe_state,
    count_minimal_fw_moe_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.minimal_kalman_delta import (
    MinimalKalmanDeltaLayer,
    MinimalKalmanDeltaState,
    clone_minimal_kalman_state,
    count_minimal_kalman_live_state_floats,
)
from ruleshift.phase8.track_a.flagships.sbrm_pebf_cste import (
    SBRMPEBFCSTELayer,
    SBRMPEBFCSTEState,
    clone_sbrm_cste_state,
    count_sbrm_cste_live_state_floats,
)

__all__ = [
    "FLAGSHIP_ARCHS",
    "FlagshipModelConfig",
    "FlagshipBlock",
    "FlagshipATCDFinalBlock",
    "FlagshipSequenceLM",
    "build_flagship_model",
    "clone_flagship_state_tree",
    "count_flagship_live_state_floats",
    "split_track_a_weight_decay_params",
    "clip_track_a_gradients",
    "ContextRoPEGDNState",
    "ContextRoPEGDNLayer",
    "clone_context_rope_gdn_state",
    "count_context_rope_gdn_live_state_floats",
    "DFSDNv2State",
    "DFSDNv2Layer",
    "clone_df_sdn_state",
    "count_df_sdn_live_state_floats",
    "rb_cusum_chunk",
    "BayesDeltaSRv2State",
    "BayesDeltaSRv2Layer",
    "ATCDHeadState",
    "ATCDLogitHead",
    "clone_bayes_delta_state",
    "count_bayes_delta_live_state_floats",
    "rb_cusum_chunk_parallel",
    "MinimalFWMoEState",
    "CleanGDNLayer",
    "MinimalFastWeightMoELayer",
    "clone_minimal_fw_moe_state",
    "count_minimal_fw_moe_live_state_floats",
    "MinimalKalmanDeltaState",
    "MinimalKalmanDeltaLayer",
    "clone_minimal_kalman_state",
    "count_minimal_kalman_live_state_floats",
    "SBRMPEBFCSTEState",
    "SBRMPEBFCSTELayer",
    "clone_sbrm_cste_state",
    "count_sbrm_cste_live_state_floats",
]
