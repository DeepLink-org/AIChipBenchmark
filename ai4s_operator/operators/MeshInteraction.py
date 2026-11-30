"""
GraphCastMeshInteractionStep (JAX) - one spherical mesh processor step.

From: google-deepmind/graphcast
      graphcast/typed_graph_net.py:InteractionNetwork
      graphcast/deep_typed_graph_net.py:DeepTypedGraphNet._process_step
AI4S domain: weather / multiscale icosahedral mesh dynamics.
source_framework: GraphCast JAX/Haiku -> this sample: JAX-only, single-file.

Core operation:
  1. gather sender/receiver mesh atmospheric states for every mesh edge
  2. edge MLP on concat[edge, node_sender, node_receiver]
  3. segment_sum messages onto receiver mesh nodes
  4. node MLP update
  5. node and edge residuals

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


def mesh_interaction_step(params, node_feat, edge_feat, senders, receivers):
    n_nodes, _ = node_feat.shape

    edge_in = jnp.concatenate(
        [edge_feat, node_feat[senders], node_feat[receivers]], axis=-1)
    edge_delta = edge_in @ params["e_w1"] + params["e_b1"]
    edge_delta = jax.nn.swish(edge_delta)
    edge_delta = edge_delta @ params["e_w2"] + params["e_b2"]
    edge_delta = layer_norm(
        edge_delta, params["e_ln_scale"], params["e_ln_offset"])
    edge_out = edge_feat + edge_delta

    agg = jax.ops.segment_sum(edge_delta, receivers, num_segments=n_nodes)
    node_in = jnp.concatenate([node_feat, agg], axis=-1)
    node_delta = node_in @ params["n_w1"] + params["n_b1"]
    node_delta = jax.nn.swish(node_delta)
    node_delta = node_delta @ params["n_w2"] + params["n_b2"]
    node_delta = layer_norm(
        node_delta, params["n_ln_scale"], params["n_ln_offset"])
    node_out = node_feat + node_delta
    return node_out, edge_out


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
    n_w1, n_b1 = dense(keys[2], 2 * d, h)
    n_w2, n_b2 = dense(keys[3], h, d)
    return {
        "e_w1": e_w1, "e_b1": e_b1, "e_w2": e_w2, "e_b2": e_b2,
        "e_ln_scale": jnp.ones((d,)), "e_ln_offset": jnp.zeros((d,)),
        "n_w1": n_w1, "n_b1": n_b1, "n_w2": n_w2, "n_b2": n_b2,
        "n_ln_scale": jnp.ones((d,)), "n_ln_offset": jnp.zeros((d,)),
    }


class Model:
    def __init__(self, latent_size=512, hidden_size=512, seed=0):
        self.params = init_params(jax.random.PRNGKey(seed), latent_size,
                                  hidden_size)

    def eval(self):
        return self

    def __call__(self, node_feat, edge_feat, senders, receivers):
        return mesh_interaction_step(
            self.params, node_feat, edge_feat, senders, receivers)


# ==========================================
# Hyperparameters & Data Generation
# ==========================================
LATENT = 512
HIDDEN = 512
N_MESH_NODES = 40962
N_MESH_EDGES = 327660


def get_inputs():
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    node_feat = jax.random.normal(k1, (N_MESH_NODES, LATENT))
    edge_feat = jax.random.normal(k2, (N_MESH_EDGES, LATENT))
    senders = jax.random.randint(
        k3, (N_MESH_EDGES,), 0, N_MESH_NODES).astype(jnp.int32)
    receivers = jax.random.randint(
        k4, (N_MESH_EDGES,), 0, N_MESH_NODES).astype(jnp.int32)
    return [node_feat, edge_feat, senders, receivers]


def get_init_inputs():
    return [LATENT, HIDDEN]


if __name__ == "__main__":
    m = Model(*get_init_inputs()).eval()
    inp = get_inputs()
    fn = jax.jit(lambda *a: m(*a))
    node_out, edge_out = fn(*inp)
    node_out.block_until_ready()
    print(type(node_out), node_out.shape, edge_out.shape)
    assert node_out.shape == (N_MESH_NODES, LATENT)
    assert edge_out.shape == (N_MESH_EDGES, LATENT)
    print("ok")
