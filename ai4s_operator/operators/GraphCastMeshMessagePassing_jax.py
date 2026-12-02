"""
GraphCastMeshMessagePassing (JAX) - one GraphCast processor message-passing step
(InteractionNetwork: edge-update MLP -> segment-sum aggregation -> node-update
MLP, with node/edge residuals). Core repeated compute of GEML. JAX-native.

From: google-deepmind/graphcast
      graphcast/typed_graph_net.py:InteractionNetwork (_edge_update / _node_update)
      graphcast/deep_typed_graph_net.py:DeepTypedGraphNet._process_step (residuals)
Model: ECCC GEML 1.0 (HF ECCC-ASTD-MRD/geml) = 1/4-deg, 13-level GraphCast
       (Lam et al. 2023), JAX/Haiku.
ai4s_domain: weather / mesh graph message passing.
source_framework: JAX/Haiku  ->  this sample: JAX (jax.numpy), single-file.

Core operation (one processor step on the icosahedral mesh graph):
  1. gather sender/receiver node features for every edge
  2. edge MLP:  e' = LayerNorm(MLP(concat[edge, node[senders], node[receivers]]))
  3. aggregate: agg[r] = segment_sum over edges with receiver r
  4. node MLP:  n' = LayerNorm(MLP(concat[node, agg]))
  5. residuals: node_out = node + n' ;  edge_out = edge + e'
  Each MLP = Dense(->hidden) -> swish -> Dense(->latent) -> LayerNorm
  (mlp_hidden_size=512, mlp_num_hidden_layers=1).

Notes:
  - JAX-only (jax, jax.numpy). The original uses hk.nets.MLP / hk.LayerNorm /
    jraph.segment_sum; here reimplemented with jnp matmuls, a hand-written
    LayerNorm, jax.nn.swish, and jax.ops.segment_sum (which jraph.segment_sum
    wraps). No haiku/jraph dependency, so the sample is single-file.
  - Parameters are an explicit pytree (dict of jnp arrays), in keeping with JAX's
    functional style; `mesh_message_passing` is a pure, jit-able function.
  - include_sent_messages_in_node_update=False (GraphCast processor default):
    node update aggregates only RECEIVED edge messages.
  - Activation: swish (GraphCast model builder passes activation="swish").
  - This single step has UNSHARED weights and repeats 16x in the processor
    (num_message_passing_steps=16); the same primitive forms the grid->mesh
    encoder and mesh->grid decoder. One step is extracted.
  - STATIC extraction: GEML not executed; shapes/config from the public GraphCast
    source + the 1/4-deg/13-level configuration. Numerical equivalence vs the
    original checkpoint is NOT verified. Graph connectivity (senders/receivers)
    is random indices for shape/timing only (real graph = multi-mesh icosahedral
    connectivity).

reason_for_inclusion: GraphCast's dominant repeated primitive; mesh graph
message passing with scatter/gather is a top-priority AI4S pattern.
"""

import jax
import jax.numpy as jnp


# ==========================================
# Helper
# ==========================================
def layer_norm(x, scale, offset, eps=1e-5):
    """Per-feature LayerNorm over the last axis (matches hk.LayerNorm)."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * scale + offset


# ==========================================
# Core mesh message-passing step (explicit pytree params + tensors)
# ==========================================
def mesh_message_passing(params, node_feat, edge_feat, senders, receivers):
    """
    params: dict of jnp arrays (see init_params).
    node_feat: [N_nodes, D], edge_feat: [N_edges, D],
    senders/receivers: [N_edges] int32.
    Returns (node_out [N_nodes, D], edge_out [N_edges, D]).
    """
    N, D = node_feat.shape

    # --- edge update: e' = LN(MLP([edge, node[senders], node[receivers]])) ---
    msg_in = jnp.concatenate(
        [edge_feat, node_feat[senders], node_feat[receivers]], axis=-1
    )  # [E, 3D]
    e = msg_in @ params["e_w1"] + params["e_b1"]
    e = jax.nn.swish(e)
    e = e @ params["e_w2"] + params["e_b2"]
    e = layer_norm(e, params["e_ln_scale"], params["e_ln_offset"])  # message

    # --- aggregate received messages per node (segment_sum) ---
    agg = jax.ops.segment_sum(e, receivers, num_segments=N)  # [N, D]

    # --- node update: n' = LN(MLP([node, agg])) ---
    node_in = jnp.concatenate([node_feat, agg], axis=-1)  # [N, 2D]
    n = node_in @ params["n_w1"] + params["n_b1"]
    n = jax.nn.swish(n)
    n = n @ params["n_w2"] + params["n_b2"]
    n = layer_norm(n, params["n_ln_scale"], params["n_ln_offset"])

    # --- residuals ---
    edge_out = edge_feat + e
    node_out = node_feat + n
    return node_out, edge_out


# ==========================================
# Parameter init (analogue of Model.__init__)
# ==========================================
def init_params(key, latent_size=512, hidden_size=512):
    D, Hd = latent_size, hidden_size
    keys = jax.random.split(key, 4)

    def dense(k, fan_in, fan_out):
        w = jax.random.normal(k, (fan_in, fan_out)) * (1.0 / fan_in ** 0.5)
        b = jnp.zeros((fan_out,))
        return w, b

    e_w1, e_b1 = dense(keys[0], 3 * D, Hd)   # edge MLP in = 3D
    e_w2, e_b2 = dense(keys[1], Hd, D)
    n_w1, n_b1 = dense(keys[2], 2 * D, Hd)   # node MLP in = 2D
    n_w2, n_b2 = dense(keys[3], Hd, D)
    return {
        "e_w1": e_w1, "e_b1": e_b1, "e_w2": e_w2, "e_b2": e_b2,
        "e_ln_scale": jnp.ones((D,)), "e_ln_offset": jnp.zeros((D,)),
        "n_w1": n_w1, "n_b1": n_b1, "n_w2": n_w2, "n_b2": n_b2,
        "n_ln_scale": jnp.ones((D,)), "n_ln_offset": jnp.zeros((D,)),
    }


# ==========================================
# Model wrapper (mirrors the torch harness contract: Model(*get_init_inputs())(*get_inputs()))
# ==========================================
class Model:
    def __init__(self, latent_size: int = 512, hidden_size: int = 512, seed: int = 0):
        self.params = init_params(jax.random.PRNGKey(seed), latent_size, hidden_size)

    def eval(self):  # JAX has no train/eval mode; no-op for harness compatibility
        return self

    def __call__(self, node_feat, edge_feat, senders, receivers):
        return mesh_message_passing(self.params, node_feat, edge_feat, senders, receivers)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
LATENT = 512        # GraphCast latent_size (node & edge), 1/4-deg model
HIDDEN = 512        # mlp_hidden_size
N_NODES = 40962     # icosahedral mesh_size=6: 10*4^6 + 2
N_EDGES = 327660    # multi-mesh directed edges (derived/approx; confirm by building mesh)



PROFILES = {
    "default-small": {'LATENT': 32, 'HIDDEN': 32, 'N_NODES': 162, 'N_EDGES': 960},
    "source-shape": {'LATENT': LATENT, 'HIDDEN': HIDDEN, 'N_NODES': N_NODES, 'N_EDGES': N_EDGES},
}
DEFAULT_PROFILE = "default-small"


def get_profile(profile_name=None):
    profile_name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return dict(PROFILES[profile_name])
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {tuple(PROFILES)}") from exc


def get_inputs(profile_name=None):
    profile = get_profile(profile_name)
    LATENT = profile['LATENT']
    N_NODES = profile['N_NODES']
    N_EDGES = profile['N_EDGES']
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    node_feat = jax.random.normal(k1, (N_NODES, LATENT))
    edge_feat = jax.random.normal(k2, (N_EDGES, LATENT))
    senders = jax.random.randint(k3, (N_EDGES,), 0, N_NODES).astype(jnp.int32)
    receivers = jax.random.randint(k4, (N_EDGES,), 0, N_NODES).astype(jnp.int32)
    return [node_feat, edge_feat, senders, receivers]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    LATENT = profile['LATENT']
    HIDDEN = profile['HIDDEN']
    return [LATENT, HIDDEN]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inp = get_inputs()
    fn = jax.jit(lambda *a: m(*a))   # compile the pure step via XLA
    node_out, edge_out = fn(*inp)
    node_out.block_until_ready()
    print(type(node_out), node_out.shape, edge_out.shape)
    assert node_out.shape == (N_NODES, LATENT) and edge_out.shape == (N_EDGES, LATENT)
    print("ok")
