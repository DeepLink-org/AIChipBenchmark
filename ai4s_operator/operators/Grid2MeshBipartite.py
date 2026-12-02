"""
GraphCastGrid2MeshBipartiteMessage (JAX) - receiver-side grid->mesh update.

From: google-deepmind/graphcast
      graphcast/typed_graph_net.py:InteractionNetwork
      graphcast/deep_typed_graph_net.py:DeepTypedGraphNet._process_step
AI4S domain: weather / Earth latitude-longitude grid to spherical mesh.
source_framework: GraphCast JAX/Haiku -> this sample: JAX-only, single-file.

Core operation:
  1. gather sender grid latent and receiver mesh latent for each spherical edge
  2. edge MLP on concat[edge, grid_sender, mesh_receiver]
  3. segment_sum edge messages onto mesh receivers
  4. mesh receiver MLP update
  5. residuals on edge messages and mesh latent state

Precision contract:
  This operator is numerically aligned with GraphCast's typed_graph_net
  InteractionNetwork substructure when the same explicit params, node/edge
  features, senders, and receivers are used. See compare_sample_ops_precision.py.
"""

import jax
import jax.numpy as jnp


def layer_norm(x, scale, offset, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * scale + offset


def mlp_ln(x, w1, b1, w2, b2, ln_scale, ln_offset):
    x = x @ w1 + b1
    x = jax.nn.swish(x)
    x = x @ w2 + b2
    return layer_norm(x, ln_scale, ln_offset)


def grid2mesh_bipartite_message(params, grid_latent, mesh_latent, edge_feat,
                                senders, receivers):
    """Returns updated mesh receiver latent and updated edge features."""
    edge_in = jnp.concatenate(
        [edge_feat, grid_latent[senders], mesh_latent[receivers]], axis=-1)
    edge_delta = mlp_ln(
        edge_in,
        params["e_w1"], params["e_b1"],
        params["e_w2"], params["e_b2"],
        params["e_ln_scale"], params["e_ln_offset"])
    edge_out = edge_feat + edge_delta

    agg = jax.ops.segment_sum(
        edge_delta, receivers, num_segments=mesh_latent.shape[0])
    mesh_in = jnp.concatenate([mesh_latent, agg], axis=-1)
    mesh_delta = mlp_ln(
        mesh_in,
        params["m_w1"], params["m_b1"],
        params["m_w2"], params["m_b2"],
        params["m_ln_scale"], params["m_ln_offset"])
    mesh_out = mesh_latent + mesh_delta
    return mesh_out, edge_out


def init_params(key, latent_size=512, hidden_size=512):
    d, h = latent_size, hidden_size
    keys = jax.random.split(key, 4)

    def dense(k, fan_in, fan_out):
        return (
            jax.random.normal(k, (fan_in, fan_out)) * (1.0 / fan_in ** 0.5),
            jnp.zeros((fan_out,)),
        )

    e_w1, e_b1 = dense(keys[0], 3 * d, h)
    e_w2, e_b2 = dense(keys[1], h, d)
    m_w1, m_b1 = dense(keys[2], 2 * d, h)
    m_w2, m_b2 = dense(keys[3], h, d)
    return {
        "e_w1": e_w1, "e_b1": e_b1, "e_w2": e_w2, "e_b2": e_b2,
        "e_ln_scale": jnp.ones((d,)), "e_ln_offset": jnp.zeros((d,)),
        "m_w1": m_w1, "m_b1": m_b1, "m_w2": m_w2, "m_b2": m_b2,
        "m_ln_scale": jnp.ones((d,)), "m_ln_offset": jnp.zeros((d,)),
    }


class Model:
    def __init__(self, latent_size=512, hidden_size=512, seed=0):
        self.params = init_params(jax.random.PRNGKey(seed), latent_size,
                                  hidden_size)

    def eval(self):
        return self

    def __call__(self, grid_latent, mesh_latent, edge_feat, senders, receivers):
        return grid2mesh_bipartite_message(
            self.params, grid_latent, mesh_latent, edge_feat, senders,
            receivers)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
LATENT = 512
HIDDEN = 512
N_GRID_NODES = 1038240
N_MESH_NODES = 40962
N_GRID2MESH_EDGES = 1618745



PROFILES = {
    "default-small": {'LATENT': 32, 'HIDDEN': 32, 'N_GRID_NODES': 2048, 'N_MESH_NODES': 162, 'N_GRID2MESH_EDGES': 4096},
    "source-shape": {'LATENT': LATENT, 'HIDDEN': HIDDEN, 'N_GRID_NODES': N_GRID_NODES, 'N_MESH_NODES': N_MESH_NODES, 'N_GRID2MESH_EDGES': N_GRID2MESH_EDGES},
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
    N_GRID_NODES = profile['N_GRID_NODES']
    N_MESH_NODES = profile['N_MESH_NODES']
    N_GRID2MESH_EDGES = profile['N_GRID2MESH_EDGES']
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    grid_latent = jax.random.normal(k1, (N_GRID_NODES, LATENT))
    mesh_latent = jax.random.normal(k2, (N_MESH_NODES, LATENT))
    edge_feat = jax.random.normal(k3, (N_GRID2MESH_EDGES, LATENT))
    senders = jax.random.randint(
        k4, (N_GRID2MESH_EDGES,), 0, N_GRID_NODES).astype(jnp.int32)
    receivers = jax.random.randint(
        k5, (N_GRID2MESH_EDGES,), 0, N_MESH_NODES).astype(jnp.int32)
    return [grid_latent, mesh_latent, edge_feat, senders, receivers]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    LATENT = profile['LATENT']
    HIDDEN = profile['HIDDEN']
    return [LATENT, HIDDEN]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inp = get_inputs()
    fn = jax.jit(lambda *a: m(*a))
    mesh_out, edge_out = fn(*inp)
    mesh_out.block_until_ready()
    print(type(mesh_out), mesh_out.shape, edge_out.shape)
    assert mesh_out.shape == (N_MESH_NODES, LATENT)
    assert edge_out.shape == (N_GRID2MESH_EDGES, LATENT)
    print("ok")
