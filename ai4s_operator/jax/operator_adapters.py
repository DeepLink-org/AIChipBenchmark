"""Explicit pure-function bindings for the five supplied GraphCast operators.

Weights, feature inputs and integer topology remain dynamic arguments to JIT.
No Model-bound JIT closure is used for execution or gradient differentiation.
"""
ADAPTER_VERSION = "graphcast-explicit-pytrees-v1"
CORES = {
    "GraphCastMeshMessagePassing_jax": "mesh_message_passing",
    "MeshInteraction": "mesh_interaction_step",
    "Grid2MeshBipartite": "grid2mesh_bipartite_message",
    "Mesh2GridDecode": "mesh2grid_bipartite_decode",
    "MeshMessagePassingEdgeNodeUpdate": "mesh_message_passing_edge_node_update",
}
ATTRIBUTE_PARAMS = (
    "edge_w1", "edge_b1", "edge_w2", "edge_b2", "edge_ln_weight", "edge_ln_bias",
    "node_w1", "node_b1", "node_w2", "node_b2", "node_ln_weight", "node_ln_bias",
)
SMALL_SHAPES = {
    "LATENT": 16, "HIDDEN": 16, "BATCH": 1,
    "N_NODES": 64, "NUM_NODES": 64, "N_MESH_NODES": 64, "N_GRID_NODES": 128,
    "N_EDGES": 256, "NUM_EDGES": 256, "N_MESH_EDGES": 256,
    "N_GRID2MESH_EDGES": 256, "N_MESH2GRID_EDGES": 256,
}


def configure_profile(module, name, profile):
    if name not in CORES:
        raise ValueError(f"JAX import detected but no pure-function adapter registered for {name}")
    if profile == "small":
        for key, value in SMALL_SHAPES.items():
            if hasattr(module, key):
                setattr(module, key, value)
    elif profile != "canonical":
        raise ValueError(f"unknown profile: {profile}")


def create_case(module, name, seed):
    model = module.Model(*module.get_init_inputs(), seed=seed)
    inputs = tuple(module.get_inputs())
    if name == "MeshMessagePassingEdgeNodeUpdate":
        return {"params": {key: getattr(model, key) for key in ATTRIBUTE_PARAMS},
                "values": inputs, "indices": (model.senders, model.receivers),
                "static": {"eps": model.eps}}
    return {"params": model.params, "values": inputs[:-2], "indices": inputs[-2:], "static": {}}


def bind_forward(module, name, static):
    core = getattr(module, CORES[name])
    if name == "MeshMessagePassingEdgeNodeUpdate":
        def forward(params, values, indices):
            return core(*values, *indices, *(params[key] for key in ATTRIBUTE_PARAMS), eps=static["eps"])
    else:
        def forward(params, values, indices):
            return core(params, *values, *indices)
    return forward
