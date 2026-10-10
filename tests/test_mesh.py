"""3D workflow: per-texel surface weights (fix #9) and the mesh routes."""
import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from flaca.mesh import face_texel_triangles, resample_weights, texel_weights


def _mesh(vertices, faces, uv):
    return trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=np.asarray(uv, float)))


def _brute_force(mesh, w, h):
    """Reference: every texel center tested against every triangle."""
    tri = face_texel_triangles(mesh, w, h)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = xx + 0.5, yy + 0.5
    weights = np.zeros((h, w))
    for t, area in zip(tri, mesh.area_faces):
        e = [(t[(i + 1) % 3, 0] - t[i, 0]) * (cy - t[i, 1]) - (t[(i + 1) % 3, 1] - t[i, 1]) * (cx - t[i, 0])
             for i in range(3)]
        inside = ((e[0] >= 0) & (e[1] >= 0) & (e[2] >= 0)) | ((e[0] <= 0) & (e[1] <= 0) & (e[2] <= 0))
        if inside.any():
            weights[inside] += area / inside.sum()
        else:
            c = t.mean(axis=0)
            weights[int(np.clip(c[1], 0, h - 1)), int(np.clip(c[0], 0, w - 1))] += area
    return weights


def _random_uv_mesh(rng, subdivisions=2, tiled=False):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    n = len(sphere.faces)
    vertices = sphere.vertices[sphere.faces].reshape(-1, 3) * rng.uniform(0.5, 3)
    size = rng.choice([0.002, 0.02, 0.15], size=n)[:, None, None]   # sub-texel to large triangles
    uv = rng.uniform(0, 1, (n, 1, 2)) + rng.uniform(-1, 1, (n, 3, 2)) * size
    if tiled:
        uv += 1.0
    return _mesh(vertices, np.arange(3 * n).reshape(n, 3), uv.reshape(-1, 2))


@pytest.mark.parametrize("seed,size,tiled", [(0, (128, 128), False), (1, (61, 47), False), (2, (90, 70), True)])
def test_weights_match_brute_force_and_add_up_to_the_area(seed, size, tiled):
    mesh = _random_uv_mesh(np.random.default_rng(seed), tiled=tiled)
    weights, covered = texel_weights(mesh, *size)
    ref = _brute_force(mesh, *size)
    assert np.abs(weights - ref).max() < 1e-5 * ref.max()
    assert np.array_equal(covered, ref > 0)
    assert abs(weights.sum(dtype=np.float64) - mesh.area) < 1e-5 * mesh.area


def test_texture_density_does_not_change_the_areas():
    """Two squares of 1 unit² each; one gets 3/4 of the texture, the other 1/4."""
    m = _mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]],
              [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
              [[0, 0], [0.75, 0], [0.75, 1], [0, 1], [0.75, 0], [1, 0], [1, 1], [0.75, 1]])
    weights, covered = texel_weights(m, 64, 64)
    assert covered.all()
    left, right = weights[:, :48], weights[:, 48:]
    assert abs(left.sum() - 1.0) < 1e-6 and abs(right.sum() - 1.0) < 1e-6
    assert np.allclose(left, left[0, 0]) and np.allclose(right, 3 * left[0, 0])  # a right texel covers 3x more


def test_tiny_triangles_keep_their_area():
    m = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [[0.50, 0.50], [0.501, 0.50], [0.50, 0.501]])
    weights, covered = texel_weights(m, 32, 32)
    assert covered.sum() == 1 and abs(weights.sum() - 0.5) < 1e-7


def test_resampled_weights_keep_their_sum():
    w = np.random.default_rng(3).random((100, 80)).astype(np.float32)
    small = resample_weights(w, (40, 50))
    assert small.shape == (50, 40) and abs(small.sum() - w.sum()) < 1e-3


# ---------------------------------------------------------------- routes

TWO_SQUARES_OBJ = b"""v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 2 0 0
v 3 0 0
v 3 1 0
v 2 1 0
vt 0 0
vt 0.75 0
vt 0.75 1
vt 0 1
vt 0.75 0
vt 1 0
vt 1 1
vt 0.75 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
f 5/5 6/6 7/7
f 5/5 7/7 8/8
"""


def _texture_png():
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :48] = (180, 90, 60)
    tex[:, 48:] = (60, 90, 160)
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, "PNG")
    return buf.getvalue()


def _upload(client, unit="cm", obj=TWO_SQUARES_OBJ):
    return client.post("/api/v1/meshes", data={"unit": unit},
                       files={"obj_file": ("two.obj", obj, "text/plain"), "tex_file": ("tex.png", _texture_png(), "image/png")})


def test_mesh_areas_are_surface_weighted(client):
    r = _upload(client)
    assert r.status_code == 200, r.text
    up = r.json()
    assert up["url"] == f"/color/check/{up['id']}" and up["mesh"]["unit"] == "cm" and up["mesh"]["area"] == 2.0
    assert client.get(up["url"]).status_code == 200
    aid = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 2}}).json()["id"]
    data = client.get(f"/api/v1/analyses/{aid}").json()
    by_texels = sorted(round(c["percent"]) for c in data["clusters"])
    assert by_texels == [25, 75]                                   # texel shares
    for c in data["clusters"]:
        assert abs(c["area_mesh"] - 1.0) < 1e-5                    # but equal real areas
        assert abs(c["percent_surface"] - 50.0) < 1e-3
        assert abs(c["area_mesh_mm2"] - 100.0) < 1e-3              # 1 cm² = 100 mm²
    assert data["mesh"]["weighted"] and abs(data["mesh"]["measured_area"] - 2.0) < 1e-5

    # the unit only relabels the areas
    mm = client.put(f"/api/v1/analyses/{aid}/mesh", json={"unit": "mm"}).json()
    assert [round(c["area_mesh_mm2"], 4) for c in mm["clusters"]] == [1.0, 1.0]
    assert client.put(f"/api/v1/analyses/{aid}/mesh", json={"unit": "km"}).status_code == 400

    # exports carry the areas
    csv = client.get(f"/api/v1/analyses/{aid}/export.csv").text
    assert "area_model_units2" in csv and "percent_surface" in csv

    # the viewer and its model
    viewer = client.get(data["mesh"]["viewer_url"])
    assert viewer.status_code == 200 and "/static/vendor/three-0.126.0/three.min.js" in viewer.text
    assert client.get("/static/vendor/three-0.126.0/OBJLoader.js").status_code == 200
    model = client.get(data["mesh"]["model_url"])
    assert model.status_code == 200 and model.text.startswith("v 0 0 0")


def test_mesh_shrink_img_resamples_the_weights(client):
    up = _upload(client, unit="m").json()
    aid = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 2, "shrink_img": 0.5}}).json()["id"]
    data = client.get(f"/api/v1/analyses/{aid}").json()
    assert sorted(round(c["area_mesh"], 3) for c in data["clusters"]) == [1.0, 1.0]


def test_mesh_errors_and_old_urls(client):
    bad = _upload(client, obj=b"this is not a model")
    assert bad.status_code == 400 and "no triangles" in bad.json()["message"]
    no_uv = _upload(client, obj=b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    assert no_uv.status_code == 400 and "UV" in no_uv.json()["message"]
    assert _upload(client, unit="inch").status_code == 400
    page = client.post("/api/process_mesh", files={"obj_file": ("x.obj", b"junk", "text/plain"),
                                                   "tex_file": ("t.png", _texture_png(), "image/png")})
    assert page.status_code == 400 and "could not be used" in page.text  # an error page, not JSON
    assert client.get("/mesh_upload", follow_redirects=False).headers["location"] == "/mesh"
    assert client.get("/view_mesh/abc", follow_redirects=False).headers["location"] == "/mesh/view/abc"
    assert client.get("/mesh/view/does-not-exist").status_code == 410


def test_photo_analyses_have_no_viewer(client, small_photo_png):
    up = client.post("/api/v1/uploads", files={"file": ("p.png", small_photo_png, "image/png")}).json()
    aid = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 2}}).json()["id"]
    assert client.get(f"/mesh/view/{aid}").status_code == 404
    assert client.get(f"/api/v1/analyses/{aid}/model.obj").status_code == 404
