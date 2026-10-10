"""3D mesh workflow: which texture pixels (texels) the model uses, and how much surface each one covers.

A texel's color stands for a piece of the model's surface, but texels are not all
the same size on the model: the UV layout can give one part of the object many
texels per cm² and another part few. Counting texels therefore misstates surface
shares. texel_weights() fixes this: every triangle's 3D area is spread evenly over
the texels whose centers lie inside its UV triangle, so the weights of a group of
texels add up to the real surface they cover (in model units², i.e. m², cm² or mm²
depending on what one unit of the model is).
"""
import numpy as np

UNITS_MM = {"m": 1000.0, "cm": 10.0, "mm": 1.0}   # millimeters per model unit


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
    if len(uv) != len(mesh.vertices):
        raise MeshError("The model's texture coordinates do not match its vertices.")
    return mesh


def uv_pixel_coords(uv, width, height):
    """UV (0..1, v up) -> texture pixel coordinates (x right, y down; texel (i, j) has its center at i + 0.5, j + 0.5)."""
    uv = np.asarray(uv, dtype=np.float64)
    px = np.empty(uv.shape, dtype=np.float64)
    px[..., 0] = uv[..., 0] * width
    px[..., 1] = (1.0 - uv[..., 1]) * height
    return px


def face_texel_triangles(mesh, width, height):
    """(F, 3, 2) texel coordinates of every face's UV triangle.

    Tiled UVs (outside 0..1) are moved by whole texture repeats so that each
    triangle's center lies on the texture.
    """
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)[np.asarray(mesh.faces)]
    uv = uv - np.floor(uv.mean(axis=1, keepdims=True))
    return uv_pixel_coords(uv, width, height)


def _spans(tri, width, height):
    """Horizontal runs of texel centers inside each triangle.

    Returns (face, row, first column, count) per run; boundary centers count as inside.
    """
    ys = tri[..., 1]
    lo = np.maximum(np.ceil(ys.min(axis=1) - 0.5), 0).astype(np.int64)
    hi = np.minimum(np.floor(ys.max(axis=1) - 0.5), height - 1).astype(np.int64)
    n_rows = np.maximum(hi - lo + 1, 0)
    face = np.repeat(np.arange(len(tri)), n_rows)
    starts = np.cumsum(n_rows) - n_rows
    row = lo[face] + (np.arange(len(face)) - starts[face])
    yc = row + 0.5
    xmin = np.full(len(face), np.inf)
    xmax = np.full(len(face), -np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        x0, y0 = tri[face, a, 0], tri[face, a, 1]
        x1, y1 = tri[face, b, 0], tri[face, b, 1]
        dy = y1 - y0
        hit = (dy != 0) & (yc >= np.minimum(y0, y1)) & (yc <= np.maximum(y0, y1))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(hit, x0 + (yc - y0) * (x1 - x0) / np.where(dy != 0, dy, 1.0), np.nan)
        ok = ~np.isnan(x)
        xmin[ok] = np.minimum(xmin[ok], x[ok])
        xmax[ok] = np.maximum(xmax[ok], x[ok])
    found = np.isfinite(xmin)
    first = np.full(len(face), 0, np.int64)
    last = np.full(len(face), -1, np.int64)
    first[found] = np.maximum(np.ceil(xmin[found] - 0.5), 0).astype(np.int64)
    last[found] = np.minimum(np.floor(xmax[found] - 0.5), width - 1).astype(np.int64)
    count = np.maximum(last - first + 1, 0)
    keep = count > 0
    return face[keep], row[keep], first[keep], count[keep]


def texel_weights(mesh, width, height, band_elems=1 << 21, face_chunk=100_000):
    """(weights, covered): surface area per texel (float32, model units²) and the texels the model uses.

    The weights add up to the model's total area (mesh.area). A triangle too small
    to contain any texel center gives its area to the texel under its center.
    """
    tri = face_texel_triangles(mesh, width, height)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    runs = []
    for f0 in range(0, len(tri), face_chunk):  # bounded temporary memory for big models
        f, r, c0, n = _spans(tri[f0:f0 + face_chunk], width, height)
        runs.append(((f + f0).astype(np.int32), r.astype(np.int32), c0.astype(np.int32), n.astype(np.int32)))
    face, row, first, count = (np.concatenate(x) for x in zip(*runs))
    del runs
    per_face = np.bincount(face, weights=count, minlength=len(tri))
    weights = np.zeros((height, width), np.float32)
    covered = np.zeros((height, width), bool)

    # Each run adds its face's density to a row segment: difference arrays, cumulated band by band
    w_run = areas[face] / per_face[face]
    order = np.argsort(row, kind="stable")
    face, row, first, count, w_run = face[order], row[order], first[order], count[order], w_run[order]
    del order
    band = max(1, band_elems // (width + 1))
    for r0 in range(0, height, band):
        r1 = min(height, r0 + band)
        i0, i1 = np.searchsorted(row, [r0, r1])
        if i0 == i1:
            continue
        rr = row[i0:i1] - r0
        start = rr * (width + 1) + first[i0:i1]
        stop = start + count[i0:i1]
        n = (r1 - r0) * (width + 1)
        dens = np.bincount(start, weights=w_run[i0:i1], minlength=n) - np.bincount(stop, weights=w_run[i0:i1], minlength=n)
        hits = np.bincount(start, minlength=n) - np.bincount(stop, minlength=n)
        dens = np.cumsum(dens.reshape(r1 - r0, width + 1), axis=1)[:, :width]
        hits = np.cumsum(hits.reshape(r1 - r0, width + 1), axis=1)[:, :width] > 0
        weights[r0:r1] = np.where(hits, dens, 0.0)
        covered[r0:r1] = hits

    tiny = np.flatnonzero(per_face == 0)
    if len(tiny):
        c = tri[tiny].mean(axis=1)
        cx = np.clip(np.floor(c[:, 0]), 0, width - 1).astype(np.int64)
        cy = np.clip(np.floor(c[:, 1]), 0, height - 1).astype(np.int64)
        flat = cy * width + cx
        np.add.at(weights.reshape(-1), flat, areas[tiny].astype(np.float32))
        covered.reshape(-1)[flat] = True
    return weights, covered


def uv_coverage_mask(mesh, width, height):
    """uint8 mask (255 = texel used by at least one triangle), the same texels that carry surface weight."""
    return texel_weights(mesh, width, height)[1].astype(np.uint8) * 255


def area_in_mm2(area, unit):
    return float(area) * UNITS_MM[unit] ** 2


def resample_weights(weights, size):
    """Weights at another resolution (w, h), keeping their sum (for shrink_img < 1)."""
    import cv2
    if (weights.shape[1], weights.shape[0]) == tuple(size):
        return weights
    total = float(weights.sum(dtype=np.float64))
    small = cv2.resize(weights.astype(np.float32), size, interpolation=cv2.INTER_AREA).astype(np.float64)
    s = small.sum()
    return (small * (total / s)).astype(np.float32) if s > 0 else small.astype(np.float32)
