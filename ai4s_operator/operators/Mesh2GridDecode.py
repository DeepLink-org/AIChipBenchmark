"""
GraphCastMesh2GridBipartiteDecode (JAX) - receiver-side mesh->grid update.

From: google-deepmind/graphcast
      graphcast/typed_graph_net.py:InteractionNetwork
      graphcast/deep_typed_graph_net.py:DeepTypedGraphNet._process_step
AI4S domain: weather / spherical mesh to latitude-longitude output grid.
source_framework: GraphCast JAX/Haiku -> this sample: JAX-only, single-file.

Core operation:
  1. gather sender mesh latent and receiver grid latent for each mesh->grid edge
  2. edge MLP on concat[edge, mesh_sender, grid_receiver]
  3. segment_sum edge messages onto grid receivers
  4. grid receiver MLP update
  5. residuals on edge messages and grid latent state

Precision contract:
  Numerically aligns with GraphCast typed_graph_net InteractionNetwork
  substructure using identical explicit params and graph indices.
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


def mesh2grid_bipartite_decode(params, mesh_latent, grid_latent, edge_feat,
                               senders, receivers):
    """Returns updated grid receiver latent and updated edge features."""
    edge_in = jnp.concatenate(
        [edge_feat, mesh_latent[senders], grid_latent[receivers]], axis=-1)
    edge_delta = mlp_ln(
        edge_in,
        params["e_w1"], params["e_b1"],
        params["e_w2"], params["e_b2"],
        params["e_ln_scale"], params["e_ln_offset"])
    edge_out = edge_feat + edge_delta

    agg = jax.ops.segment_sum(
        edge_delta, receivers, num_segments=grid_latent.shape[0])
    grid_in = jnp.concatenate([grid_latent, agg], axis=-1)
    grid_delta = mlp_ln(
        grid_in,
        params["g_w1"], params["g_b1"],
        params["g_w2"], params["g_b2"],
        params["g_ln_scale"], params["g_ln_offset"])
    grid_out = grid_latent + grid_delta
    return grid_out, edge_out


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
    g_w1, g_b1 = dense(keys[2], 2 * d, h)
    g_w2, g_b2 = dense(keys[3], h, d)
    return {
        "e_w1": e_w1, "e_b1": e_b1, "e_w2": e_w2, "e_b2": e_b2,
        "e_ln_scale": jnp.ones((d,)), "e_ln_offset": jnp.zeros((d,)),
        "g_w1": g_w1, "g_b1": g_b1, "g_w2": g_w2, "g_b2": g_b2,
        "g_ln_scale": jnp.ones((d,)), "g_ln_offset": jnp.zeros((d,)),
    }


class Model:
    def __init__(self, latent_size=512, hidden_size=512, seed=0):
        self.params = init_params(jax.random.PRNGKey(seed), latent_size,
                                  hidden_size)

    def eval(self):
        return self

    def __call__(self, mesh_latent, grid_latent, edge_feat, senders, receivers):
        return mesh2grid_bipartite_decode(
            self.params, mesh_latent, grid_latent, edge_feat, senders,
            receivers)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
LATENT = 512
HIDDEN = 512
N_MESH_NODES = 40962
N_GRID_NODES = 1038240
N_MESH2GRID_EDGES = 3114720



PROFILES = {
    "default-small": {'LATENT': 32, 'HIDDEN': 32, 'N_GRID_NODES': 2048, 'N_MESH_NODES': 162, 'N_MESH2GRID_EDGES': 6144},
    "source-shape": {'LATENT': LATENT, 'HIDDEN': HIDDEN, 'N_GRID_NODES': N_GRID_NODES, 'N_MESH_NODES': N_MESH_NODES, 'N_MESH2GRID_EDGES': N_MESH2GRID_EDGES},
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
    N_MESH2GRID_EDGES = profile['N_MESH2GRID_EDGES']
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    mesh_latent = jax.random.normal(k1, (N_MESH_NODES, LATENT))
    grid_latent = jax.random.normal(k2, (N_GRID_NODES, LATENT))
    edge_feat = jax.random.normal(k3, (N_MESH2GRID_EDGES, LATENT))
    senders = jax.random.randint(
        k4, (N_MESH2GRID_EDGES,), 0, N_MESH_NODES).astype(jnp.int32)
    receivers = jax.random.randint(
        k5, (N_MESH2GRID_EDGES,), 0, N_GRID_NODES).astype(jnp.int32)
    return [mesh_latent, grid_latent, edge_feat, senders, receivers]


def get_init_inputs(profile_name=None):
    profile = get_profile(profile_name)
    LATENT = profile['LATENT']
    HIDDEN = profile['HIDDEN']
    return [LATENT, HIDDEN]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inp = get_inputs()
    fn = jax.jit(lambda *a: m(*a))
    grid_out, edge_out = fn(*inp)
    grid_out.block_until_ready()
    print(type(grid_out), grid_out.shape, edge_out.shape)
    assert grid_out.shape == (N_GRID_NODES, LATENT)
    assert edge_out.shape == (N_MESH2GRID_EDGES, LATENT)
    print("ok")
