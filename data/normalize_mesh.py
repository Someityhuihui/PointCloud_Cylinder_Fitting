import open3d as o3d
import numpy as np
from pathlib import Path

for ply in Path("./").glob("*.ply"):
    if "_normalized_center_and_scale" not in ply.stem:
        pcd = o3d.io.read_point_cloud(str(ply))
        points = np.asarray(pcd.points)
        pcd.points = o3d.utility.Vector3dVector((points - np.mean(points, axis=0)) / np.max(np.linalg.norm(points - np.mean(points, axis=0), axis=1)))
        o3d.io.write_point_cloud(str(ply.parent / f"{ply.stem}_normalized_center_and_scale.ply"), pcd)
        print(f"✅ {ply.name}")
        