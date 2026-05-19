import open3d as o3d
from pathlib import Path

for ply in Path("./").glob("*.ply"):
    output = ply.parent / f"{ply.stem}.pcd"
    if not output.exists():
        mesh = o3d.io.read_triangle_mesh(str(ply))
        if len(mesh.triangles) > 0:
            pcd = mesh.sample_points_uniformly(50000)
        else:
            pcd = o3d.io.read_point_cloud(str(ply))
        o3d.io.write_point_cloud(str(output), pcd)
        print(f"✅ {ply.name} -> {output.name}")
        