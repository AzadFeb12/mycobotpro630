"""Convert Elephant Robotics myGripper F100 Collada (.dae) assemblies into binary
STL meshes (in metres) ready for MuJoCo, preserving full scene-graph transforms.

Also copies the official SolidWorks-exported myCobot Pro 630 STL meshes into
assets/arm/ so the model directory is completely self-contained.
"""

from __future__ import annotations

import os
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Main\MuJoCo\mycobot_pro630")
RAW_ARM = ROOT / "raw_official" / "arm_stl"
RAW_F100 = ROOT / "raw_official" / "f100_dae"
OUT_ARM = ROOT / "assets" / "arm"
OUT_F100 = ROOT / "assets" / "f100"

# MuJoCo hard limit is 200,000 faces per mesh. Keep a comfortable safety margin.
MAX_MUJOCO_FACES = 195_000


def _local_tag(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1]


def _parse_geometry(geom_el: ET.Element) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (vertices_Nx3, faces_Mx3) for all triangle sets in <geometry>."""
    mesh_el = None
    for child in geom_el:
        if _local_tag(child) == "mesh":
            mesh_el = child
            break
    if mesh_el is None:
        return []

    sources: dict[str, np.ndarray] = {}
    for child in mesh_el:
        if _local_tag(child) == "source":
            sid = child.attrib.get("id", "")
            for sc in child:
                if _local_tag(sc) == "float_array" and sc.text:
                    arr = np.fromstring(sc.text, sep=" ", dtype=np.float64)
                    # Determine stride from accessor if present
                    stride = 3
                    for tc in child:
                        if _local_tag(tc) == "technique_common":
                            for ac in tc:
                                if _local_tag(ac) == "accessor":
                                    stride = int(ac.attrib.get("stride", "3"))
                    if stride > 0 and arr.size % stride == 0:
                        sources[sid] = arr.reshape(-1, stride)

    # Map <vertices id="..."> -> position source id
    vert_to_pos: dict[str, str] = {}
    for child in mesh_el:
        if _local_tag(child) == "vertices":
            vid = child.attrib.get("id", "")
            for inp in child:
                if _local_tag(inp) == "input" and inp.attrib.get("semantic") == "POSITION":
                    vert_to_pos[vid] = inp.attrib["source"].lstrip("#")

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for child in mesh_el:
        tag = _local_tag(child)
        if tag not in ("triangles", "polylist"):
            continue
        inputs = [c for c in child if _local_tag(c) == "input"]
        if not inputs:
            continue
        stride = max(int(inp.attrib.get("offset", "0")) for inp in inputs) + 1
        v_offset = None
        pos_src = None
        for inp in inputs:
            sem = inp.attrib.get("semantic")
            src = inp.attrib["source"].lstrip("#")
            if sem == "VERTEX":
                v_offset = int(inp.attrib.get("offset", "0"))
                pos_src = vert_to_pos.get(src, src)
            elif sem == "POSITION" and pos_src is None:
                v_offset = int(inp.attrib.get("offset", "0"))
                pos_src = src
        if pos_src not in sources or v_offset is None:
            continue
        verts = sources[pos_src][:, :3]

        p_el = next((c for c in child if _local_tag(c) == "p"), None)
        if p_el is None or not p_el.text:
            continue
        idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)

        if tag == "triangles":
            v_idx = idx[v_offset::stride]
            if v_idx.size % 3 != 0:
                v_idx = v_idx[: (v_idx.size // 3) * 3]
            faces = v_idx.reshape(-1, 3)
            out.append((verts, faces))
        else:
            vcount_el = next((c for c in child if _local_tag(c) == "vcount"), None)
            if vcount_el is None or not vcount_el.text:
                continue
            vcounts = np.fromstring(vcount_el.text, sep=" ", dtype=np.int64)
            v_idx = idx[v_offset::stride]
            tris = []
            cursor = 0
            for vc in vcounts:
                poly = v_idx[cursor : cursor + vc]
                cursor += vc
                for k in range(1, vc - 1):
                    tris.append((poly[0], poly[k], poly[k + 1]))
            if tris:
                out.append((verts, np.asarray(tris, dtype=np.int64)))
    return out


def _node_local_matrix(node_el: ET.Element) -> np.ndarray:
    """Compose Collada node transform elements in document order."""
    M = np.eye(4, dtype=np.float64)
    for child in node_el:
        tag = _local_tag(child)
        txt = (child.text or "").strip()
        if not txt:
            continue
        if tag == "matrix":
            vals = np.fromstring(txt, sep=" ", dtype=np.float64)
            if vals.size == 16:
                M = M @ vals.reshape(4, 4)
        elif tag == "translate":
            t = np.fromstring(txt, sep=" ", dtype=np.float64)
            T = np.eye(4)
            T[:3, 3] = t[:3]
            M = M @ T
        elif tag == "scale":
            s = np.fromstring(txt, sep=" ", dtype=np.float64)
            S = np.diag([s[0], s[1], s[2], 1.0])
            M = M @ S
        elif tag == "rotate":
            r = np.fromstring(txt, sep=" ", dtype=np.float64)
            ax = r[:3]
            norm = np.linalg.norm(ax)
            if norm > 0:
                ax = ax / norm
                ang = np.deg2rad(r[3])
                c, s = np.cos(ang), np.sin(ang)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.eye(4)
                R[:3, :3] = np.eye(3) + s * K + (1 - c) * (K @ K)
                M = M @ R
    return M


def load_dae_triangles(path: Path) -> tuple[np.ndarray, dict]:
    """Load all instanced triangles in metres from a Collada (.dae) file.

    Returns:
      tris: (N, 3, 3) float64 array of triangle vertices in metres
      info: dict with metadata (unit, up_axis, instance_count, parts)
    """
    tree = ET.parse(path)
    root = tree.getroot()

    unit_m = 1.0
    up_axis = "Y_UP"
    for child in root:
        if _local_tag(child) == "asset":
            for ac in child:
                if _local_tag(ac) == "unit":
                    unit_m = float(ac.attrib.get("meter", "1.0"))
                elif _local_tag(ac) == "up_axis" and ac.text:
                    up_axis = ac.text.strip()

    geometries: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for child in root:
        if _local_tag(child) == "library_geometries":
            for g in child:
                if _local_tag(g) == "geometry":
                    geometries[g.attrib.get("id", "")] = _parse_geometry(g)

    lib_nodes: dict[str, ET.Element] = {}
    for child in root:
        if _local_tag(child) == "library_nodes":
            for n in child:
                if _local_tag(n) == "node":
                    lib_nodes[n.attrib.get("id", "")] = n

    tri_chunks: list[np.ndarray] = []
    part_stats: list[tuple[str, int]] = []

    def walk(node_el: ET.Element, parent_T: np.ndarray, name_stack: list[str]) -> None:
        T = parent_T @ _node_local_matrix(node_el)
        nname = node_el.attrib.get("name", node_el.attrib.get("id", ""))
        cur_stack = name_stack + [nname]
        for c in node_el:
            tag = _local_tag(c)
            if tag == "node":
                walk(c, T, cur_stack)
            elif tag == "instance_node":
                ref = c.attrib.get("url", "").lstrip("#")
                if ref in lib_nodes:
                    walk(lib_nodes[ref], T, cur_stack)
            elif tag == "instance_geometry":
                ref = c.attrib.get("url", "").lstrip("#")
                chunks = geometries.get(ref, [])
                det = np.linalg.det(T[:3, :3])
                cnt = 0
                for verts, faces in chunks:
                    # Transform vertices in Collada units, then scale to metres
                    vh = np.hstack([verts, np.ones((len(verts), 1))])
                    vt = (vh @ T.T)[:, :3] * unit_m
                    if det < 0:
                        faces = faces[:, [0, 2, 1]]
                    tris = vt[faces]
                    tri_chunks.append(tris)
                    cnt += len(tris)
                if cnt:
                    part_stats.append(("/".join(cur_stack[-2:]), cnt))

    for child in root:
        if _local_tag(child) == "library_visual_scenes":
            for vs in child:
                if _local_tag(vs) == "visual_scene":
                    for n in vs:
                        if _local_tag(n) == "node":
                            walk(n, np.eye(4), [])

    if not tri_chunks:
        raise RuntimeError(f"No triangles found in {path}")
    all_tris = np.concatenate(tri_chunks, axis=0)

    # Collada Y_UP -> Z_UP rotation (only if Y_UP; these files are Z_UP)
    if up_axis == "Y_UP":
        R_yup_to_zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
        all_tris = all_tris @ R_yup_to_zup.T

    # Remove degenerate zero-area triangles
    e1 = all_tris[:, 1] - all_tris[:, 0]
    e2 = all_tris[:, 2] - all_tris[:, 0]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    keep = area2 > 1e-16
    all_tris = all_tris[keep]

    return all_tris, {
        "unit_m": unit_m,
        "up_axis": up_axis,
        "instances": len(part_stats),
        "raw_tris": int(len(all_tris)),
        "parts": part_stats,
    }


def vertex_cluster_decimate(tris: np.ndarray, grid_mm: float) -> np.ndarray:
    """Fast topology-preserving vertex clustering decimation on a uniform grid.

    Collapses vertices within `grid_mm` cells to their cell centroid and drops
    triangles whose vertices collapse onto duplicates. Keeps outer silhouettes
    sharp for tiny screws / fine fillets while hitting target triangle budgets.
    """
    h = grid_mm * 1e-3
    pts = tris.reshape(-1, 3)
    keys = np.floor(pts / h).astype(np.int64)
    # Encode 3D integer cell keys into structured array for fast np.unique
    keys_view = np.ascontiguousarray(keys).view(
        np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    ).ravel()
    _, inv, counts = np.unique(keys_view, return_inverse=True, return_counts=True)
    n_cells = len(counts)
    centroids = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(centroids, inv, pts)
    centroids /= counts[:, None]

    f = inv.reshape(-1, 3)
    valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[valid]
    # Remove duplicate faces with identical sorted vertex indices
    f_sorted = np.sort(f, axis=1)
    f_view = np.ascontiguousarray(f_sorted).view(
        np.dtype([("a", np.int64), ("b", np.int64), ("c", np.int64)])
    ).ravel()
    _, uniq_idx = np.unique(f_view, return_index=True)
    f = f[np.sort(uniq_idx)]
    return centroids[f]


def write_binary_stl(path: Path, tris: np.ndarray, header_text: str = "") -> None:
    tris = np.asarray(tris, dtype=np.float32)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-12)

    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    buf = np.zeros(len(tris), dtype=dt)
    buf["n"] = normals
    buf["v"] = tris
    hdr = header_text.encode("ascii", "ignore")[:80].ljust(80, b"\x00")
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(struct.pack("<I", len(tris)))
        fh.write(buf.tobytes())


def main() -> None:
    OUT_ARM.mkdir(parents=True, exist_ok=True)
    OUT_F100.mkdir(parents=True, exist_ok=True)

    print("=== Copying official myCobot Pro 630 STL meshes ===")
    for p in sorted(RAW_ARM.glob("*.STL")):
        dst = OUT_ARM / p.name
        shutil.copy2(p, dst)
        print(f"  [arm ] {p.name:15s} -> {dst.stat().st_size:8,d} B")

    print("\n=== Converting official myGripper F100 DAE -> binary STL (metres) ===")
    for p in sorted(RAW_F100.glob("*.dae")):
        tris, info = load_dae_triangles(p)
        orig_n = len(tris)
        grid_used = None
        if orig_n > MAX_MUJOCO_FACES:
            # Find smallest clustering grid (mm) that fits cleanly under MuJoCo's limit
            for g in (0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0):
                cand = vertex_cluster_decimate(tris, g)
                if len(cand) <= MAX_MUJOCO_FACES:
                    tris = cand
                    grid_used = g
                    break
        out_path = OUT_F100 / (p.stem + ".stl")
        write_binary_stl(out_path, tris, f"Elephant Robotics {p.name} converted to metres")
        pts = tris.reshape(-1, 3)
        lo, hi = pts.min(axis=0) * 1000, pts.max(axis=0) * 1000
        ext = hi - lo
        dec_str = f" (decimated grid={grid_used}mm)" if grid_used else ""
        print(
            f"  [f100] {out_path.name:30s}: inst={info['instances']:3d} "
            f"tris={orig_n:7d}->{len(tris):7d}{dec_str}"
        )
        print(
            f"         min=[{lo[0]:+7.2f},{lo[1]:+7.2f},{lo[2]:+7.2f}] "
            f"max=[{hi[0]:+7.2f},{hi[1]:+7.2f},{hi[2]:+7.2f}] "
            f"ext=[{ext[0]:6.2f},{ext[1]:6.2f},{ext[2]:6.2f}] mm"
        )


if __name__ == "__main__":
    main()
