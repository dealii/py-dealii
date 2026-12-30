"""Snapshot the current Gmsh mesh for the native tagged-connectivity bridge."""

from collections import Counter, defaultdict

import numpy as np

from ._tagged_connectivity import _read_tagged_connectivity


# Gmsh orders linear corners around the perimeter, as the bridge expects.
# The native bridge handles orientation and the deal.II tensor-product permutation.
_LINEAR_CELLS = {
    2: ("triangle", (0, 1, 2)),
    3: ("quadrilateral", (0, 1, 2, 3)),
}


def _physical_groups(model, dim):
    memberships = defaultdict(set)
    for _, physical_tag in model.getPhysicalGroups(dim):
        for entity in model.getEntitiesForPhysicalGroup(dim, physical_tag):
            memberships[entity].add(physical_tag)
    return memberships


def _physical_id(groups, kind, entity):
    if len(groups) > 1:
        raise ValueError(f"Gmsh {kind} {entity} has multiple physical groups {sorted(groups)}")
    return next(iter(groups), 0)


def _node_indices(sorted_tags, node_tags):
    indices = sorted_tags.searchsorted(node_tags)
    if np.any(indices >= len(sorted_tags)) or np.any(sorted_tags[indices] != node_tags):
        raise ValueError("Gmsh element references an unknown node tag")
    return indices


def _unsupported_type(mesh, element_type, entity, expected):
    name, dim, order, *_ = mesh.getElementProperties(element_type)
    return ValueError(
        f"Gmsh entity ({dim}, {entity}) uses unsupported element type "
        f"{element_type} ({name}, order {order}); expected {expected}"
    )


def _boundary_labels(model, cells, node_tags):
    groups = _physical_groups(model, 1)
    if not groups:
        return {}

    next_corner = np.roll(cells, -1, axis=1)
    edge_uses = Counter(
        (min(a, b), max(a, b)) for a, b in zip(cells.flat, next_corner.flat)
    )
    labels = {}
    for entity, memberships in groups.items():
        types, _, nodes = model.mesh.getElements(1, entity)
        for element_type, block in zip(types, nodes):
            if element_type != 1:
                raise _unsupported_type(model.mesh, element_type, entity, "linear lines")
            for a, b in _node_indices(node_tags, block).reshape(-1, 2):
                edge = (min(a, b), max(a, b))
                if edge_uses[edge] != 1:
                    continue
                label = _physical_id(memberships, "curve", entity)
                if labels.setdefault(edge, label) != label:
                    raise ValueError(f"Gmsh exterior edge on curve {entity} has conflicting physical IDs")
    return labels


def _read_gmsh(tria, model):
    import gmsh

    if model is not gmsh.model:
        raise TypeError("GridIn.read_gmsh expects gmsh.model from the official Gmsh Python wrapper")
    if not gmsh.isInitialized():
        raise ValueError("initialize Gmsh and generate the model mesh before reading it")
    entities = model.getEntities()
    if not model.getCurrent() and not entities:
        raise ValueError("Gmsh has no current geometric model")
    if len(model.mesh.getElementTypes(3)):
        raise ValueError("Gmsh volume cells are unsupported; expected a planar 2D mesh")

    groups = _physical_groups(model, 2)
    cell_kind = None
    connectivity = []
    materials = []
    for dim, entity in entities:
        if dim != 2:
            continue
        types, elements, nodes = model.mesh.getElements(2, entity)
        for element_type, tags, block in zip(types, elements, nodes):
            if element_type not in _LINEAR_CELLS:
                raise _unsupported_type(
                    model.mesh, element_type, entity, "linear triangles or quadrilaterals"
                )
            kind, permutation = _LINEAR_CELLS[element_type]
            if cell_kind is not None and kind != cell_kind:
                raise ValueError("mixed Gmsh triangles and quadrilaterals are unsupported")
            cell_kind = kind
            connectivity.append(block.reshape(-1, len(permutation))[:, permutation])
            material = _physical_id(groups[entity], "surface", entity)
            materials.append(np.full(len(tags), material, dtype=np.int64))
    if not connectivity:
        raise ValueError("the current Gmsh model has no 2D mesh elements; generate the mesh first")

    node_tags, coordinates, _ = model.mesh.getNodes(returnParametricCoord=False)
    order = np.argsort(node_tags)
    node_tags = node_tags[order]
    points = coordinates.reshape(-1, 3)[order]
    if not np.isfinite(points).all() or np.any(points[:, 2] != 0):
        raise ValueError("Gmsh nodes must have finite coordinates and lie in the xy plane (z = 0)")
    if np.any(node_tags[1:] == node_tags[:-1]):
        raise ValueError("Gmsh mesh has duplicate node tags")

    cells = _node_indices(node_tags, np.concatenate(connectivity))
    labels = _boundary_labels(model, cells, node_tags)
    _read_tagged_connectivity(
        tria, points=points[:, :2], cell_kind=cell_kind, cells=cells,
        material_ids=np.concatenate(materials),
        boundaries=list(labels) if labels else None,
        boundary_ids=list(labels.values()) if labels else None,
    )
