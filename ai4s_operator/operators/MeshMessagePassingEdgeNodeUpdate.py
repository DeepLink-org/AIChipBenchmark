"""MeshMessagePassingEdgeNodeUpdate - JAX GraphCast mesh processor step.

From:
  /tmp/graphcast/graphcast/typed_graph_net.py:_edge_update,_node_update
  /tmp/graphcast/graphcast/deep_typed_graph_net.py:_process_step

Core operation:
  1. Gather sender and receiver mesh-node latent features for each multimesh edge.
  2. Concatenate edge, sender, and receiver features, then run edge MLP + SiLU + LayerNorm.
  3. Segment-sum updated edge messages into receiver mesh nodes.
  4. Concatenate node and aggregated incoming edge features, then run node MLP + SiLU + LayerNorm.
  5. Add edge and node residuals at the end of the processor step.

Notes:
  - Mirrors one GraphCast `mesh_gnn` processor step for the 0.25-degree,
    mesh_size=6 checkpoint.
  - Uses production cardinalities from the GraphCast multimesh:
    40,962 mesh nodes, 327,660 directed mesh edges, latent size 512.
  - The original code builds exact icosahedral multimesh connectivity from
    GraphCast helpers. This standalone JAX sample keeps the same production
    sizes and message-passing dataflow, but uses deterministic synthetic edge
    indices so it has no dependency on the GraphCast repository.
  - Removed TypedGraph containers, Haiku modules, Xarray wrappers,
    multi-step loop, and training code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

import jax
import jax.numpy as jnp

NUM_NODES = 40962
NUM_EDGES = 327660
BATCH = 1
LATENT = 512

def layer_norm(x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float) -> jax.Array:
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  return (x - mean) * jax.lax.rsqrt(var + eps) * weight + bias

def mesh_message_passing_edge_node_update(
    node: jax.Array,
    edge: jax.Array,
    senders: jax.Array,
    receivers: jax.Array,
    edge_w1: jax.Array,
    edge_b1: jax.Array,
    edge_w2: jax.Array,
    edge_b2: jax.Array,
    edge_ln_weight: jax.Array,
    edge_ln_bias: jax.Array,
    node_w1: jax.Array,
    node_b1: jax.Array,
    node_w2: jax.Array,
    node_b2: jax.Array,
    node_ln_weight: jax.Array,
    node_ln_bias: jax.Array,
    eps: float = 1e-5,
) -> Tuple[jax.Array, jax.Array]:
  """Functional core with explicit tensors and no self references."""
  sender_attr = jnp.take(node, senders, axis=0)
  receiver_attr = jnp.take(node, receivers, axis=0)
  edge_input = jnp.concatenate((edge, sender_attr, receiver_attr), axis=-1)

  edge_delta = jnp.einsum("...i,oi->...o", edge_input, edge_w1) + edge_b1
  edge_delta = jax.nn.silu(edge_delta)
  edge_delta = jnp.einsum("...i,oi->...o", edge_delta, edge_w2) + edge_b2
  edge_delta = layer_norm(edge_delta, edge_ln_weight, edge_ln_bias, eps)

  # GraphCast node update consumes the updated edge features. Residuals are
  # added after the processor network returns.
  aggregated = jnp.zeros_like(node)
  aggregated = aggregated.at[receivers].add(edge_delta)

  node_input = jnp.concatenate((node, aggregated), axis=-1)
  node_delta = jnp.einsum("...i,oi->...o", node_input, node_w1) + node_b1
  node_delta = jax.nn.silu(node_delta)
  node_delta = jnp.einsum("...i,oi->...o", node_delta, node_w2) + node_b2
  node_delta = layer_norm(node_delta, node_ln_weight, node_ln_bias, eps)

  edge_out = edge + edge_delta
  node_out = node + node_delta
  return node_out, edge_out

@dataclass
class Model:
  num_nodes: int
  num_edges: int
  batch: int
  latent: int
  eps: float = 1e-5
  seed: int = 0

  def __post_init__(self):
    keys = jax.random.split(jax.random.PRNGKey(self.seed), 5)
    senders = jnp.arange(self.num_edges, dtype=jnp.int32) % self.num_nodes
    receivers = (senders * 17 + 23) % self.num_nodes
    self.senders = senders
    self.receivers = receivers

    self.edge_w1 = self._init_weight(keys[0], (self.latent, 3 * self.latent))
    self.edge_b1 = jnp.zeros((self.latent,), dtype=jnp.float32)
    self.edge_w2 = self._init_weight(keys[1], (self.latent, self.latent))
    self.edge_b2 = jnp.zeros((self.latent,), dtype=jnp.float32)
    self.edge_ln_weight = jnp.ones((self.latent,), dtype=jnp.float32)
    self.edge_ln_bias = jnp.zeros((self.latent,), dtype=jnp.float32)

    self.node_w1 = self._init_weight(keys[2], (self.latent, 2 * self.latent))
    self.node_b1 = jnp.zeros((self.latent,), dtype=jnp.float32)
    self.node_w2 = self._init_weight(keys[3], (self.latent, self.latent))
    self.node_b2 = jnp.zeros((self.latent,), dtype=jnp.float32)
    self.node_ln_weight = jnp.ones((self.latent,), dtype=jnp.float32)
    self.node_ln_bias = jnp.zeros((self.latent,), dtype=jnp.float32)

    self._jit_forward = jax.jit(self._forward)

  @staticmethod
  def _init_weight(key: jax.Array, shape: Tuple[int, int]) -> jax.Array:
    return jax.random.truncated_normal(
        key, lower=-2.0, upper=2.0, shape=shape, dtype=jnp.float32
    ) * jnp.asarray(0.02, dtype=jnp.float32)

  def _forward(self, node: jax.Array, edge: jax.Array) -> Tuple[jax.Array, jax.Array]:
    return mesh_message_passing_edge_node_update(
        node,
        edge,
        self.senders,
        self.receivers,
        self.edge_w1,
        self.edge_b1,
        self.edge_w2,
        self.edge_b2,
        self.edge_ln_weight,
        self.edge_ln_bias,
        self.node_w1,
        self.node_b1,
        self.node_w2,
        self.node_b2,
        self.node_ln_weight,
        self.node_ln_bias,
        self.eps,
    )

  def __call__(self, node: jax.Array, edge: jax.Array) -> Tuple[jax.Array, jax.Array]:
    return self._jit_forward(node, edge)

def get_inputs() -> List[jax.Array]:
  """Inputs for Model(...). Returns a tensor list."""
  key_node, key_edge = jax.random.split(jax.random.PRNGKey(42), 2)
  node = jax.random.normal(
      key_node, (NUM_NODES, BATCH, LATENT), dtype=jnp.float32
  )
  edge = jax.random.normal(
      key_edge, (NUM_EDGES, BATCH, LATENT), dtype=jnp.float32
  )
  return [node, edge]

def get_init_inputs() -> List[int]:
  """Positional args for Model(...), ordered to match __init__."""
  return [NUM_NODES, NUM_EDGES, BATCH, LATENT]

def _main() -> None:
  num_nodes = int(os.environ.get("AI4S_TEST_NUM_NODES", NUM_NODES))
  num_edges = int(os.environ.get("AI4S_TEST_NUM_EDGES", NUM_EDGES))
  batch = int(os.environ.get("AI4S_TEST_BATCH", BATCH))
  latent = int(os.environ.get("AI4S_TEST_LATENT", LATENT))

  model = Model(num_nodes, num_edges, batch, latent)
  key_node, key_edge = jax.random.split(jax.random.PRNGKey(42), 2)
  node = jax.random.normal(key_node, (num_nodes, batch, latent), dtype=jnp.float32)
  edge = jax.random.normal(key_edge, (num_edges, batch, latent), dtype=jnp.float32)
  node_out, edge_out = model(jax.device_put(node), jax.device_put(edge))
  node_out.block_until_ready()
  edge_out.block_until_ready()

  print("backend:", jax.default_backend())
  print("devices:", jax.devices())
  print("node_out:", node_out.shape, node_out.dtype)
  print("edge_out:", edge_out.shape, edge_out.dtype)
  print("node_mean:", float(jnp.mean(node_out)))
  print("edge_mean:", float(jnp.mean(edge_out)))

if __name__ == "__main__":
  _main()
