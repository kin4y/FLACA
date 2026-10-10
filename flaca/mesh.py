"""3D mesh workflow: which texture pixels the mesh's UV layout actually uses."""
import numpy as np
import cv2


class MeshError(ValueError):
    """A problem with the uploaded model the user can fix (the message is shown to them)."""


def load_mesh(obj_path):
    import trimesh
    try:
        mesh = trimesh.load(obj_path, force="mesh", process=False)
    except Exception:
        raise MeshError("The 3D model could not be read. Please upload a Wavefront .obj file.")
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise MeshError("The 3D model contains no triangles.")
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or len(uv) == 0:
        raise MeshError("The uploaded OBJ does not contain UV mapping coordinates.")
    return mesh


def uv_pixel_coords(uv, width, height):
    """UV (0..1, v up) -> texture pixel coordinates (x right, y down)."""
    px = np.empty((len(uv), 2), dtype=np.float64)
    px[:, 0] = uv[:, 0] * width
    px[:, 1] = (1.0 - uv[:, 1]) * height
    return px


def uv_coverage_mask(mesh, width, height):
    """uint8 mask (255 = texel used by at least one triangle).

    Triangles are filled one by one: a single fillPoly call with all of them uses
    the even-odd rule and would drop texels where UV islands overlap.
    """
    tri = uv_pixel_coords(mesh.visual.uv, width, height).astype(np.int32)[mesh.faces]
    mask = np.zeros((height, width), dtype=np.uint8)
    for t in tri:
        cv2.fillPoly(mask, [t], 255)
    return mask
