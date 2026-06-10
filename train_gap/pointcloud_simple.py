import open3d as o3d
import numpy as np
from typing import List

def compute_pointcloud_label_features(
    points: np.ndarray,
    ks: List[int],
    curvature_bins: int = 0,
    normal_z_bins: int = 0,
    add_global_stats: bool = False,
    subsample: int = 256,
) -> np.ndarray:
    """
    简化版集合特征：
    - 单一尺度 k 进行邻域 PCA，得到每点线性度/平面度/曲率与法向 z
    - 统计几何类别直方图（平面/边缘/角点）
    - 统计曲率与 |n_z| 直方图
    - 可选全局统计

    注意：仅输出几何类别直方图，并将其复制 len(ks) 份后拼接，
    因此输出长度为 len(ks) * 3。
    """
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("输入必须是 (N, 3) 的 NumPy 数组")

    N = points.shape[0]
    if N == 0:
        raise ValueError("点云为空")

    if subsample > 0 and subsample < N:
        idx = np.random.choice(N, subsample, replace=False)
        pts = points[idx]
    else:
        pts = points

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    ks_sorted = sorted(list(set(max(3, int(k)) for k in ks)))
    k_use = ks_sorted[-1]  # 仅使用一个尺度

    geom_counts = np.zeros(3, dtype=np.float32)  # [plane, edge, corner]
    curvature_values = []
    normal_z_values = []

    pts_np = np.asarray(pcd.points)
    for i in range(len(pts_np)):
        _, idxs, _ = kdtree.search_knn_vector_3d(pcd.points[i], k_use)
        neigh = pts_np[idxs, :]
        mean = np.mean(neigh, axis=0)
        cov = np.cov(neigh - mean, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.sort(evals)[::-1]
        lambda1, lambda2, lambda3 = evals
        if lambda1 <= 1e-12:
            lambda1 = 1e-12
        linearity = (lambda1 - lambda2) / lambda1
        planarity = (lambda2 - lambda3) / lambda1
        curvature = lambda3 / max(lambda1 + lambda2 + lambda3, 1e-12)
        curvature_values.append(curvature)
        normal = evecs[:, 2]
        normal_z_values.append(float(np.clip(abs(normal[2]), 0.0, 1.0)))

        if planarity > 0.8:
            geom_counts[0] += 1.0  # 平面
        elif linearity > 0.8:
            geom_counts[1] += 1.0  # 边缘
        else:
            geom_counts[2] += 1.0  # 角点/散点

    # 几何直方图归一化，并复制 len(ks) 份
    if geom_counts.sum() > 0:
        geom_counts = geom_counts / geom_counts.sum()
    geom_hist_multi = np.tile(geom_counts, (len(ks_sorted), 1)).reshape(-1)
    return geom_hist_multi.astype(np.float32)


def get_point_labels(
    points: np.ndarray,
    k: int = 30,
    threshold_plane: float = 0.8,
    threshold_edge: float = 0.8,
    curvature_bins: int = 5,
) -> dict:
    """
    为每个点返回两个标签：
    - geom_labels: {0:平面, 1:边缘, 2:角点/散点}
    - curvature_labels: 按曲率分桶后的类别 [0..curvature_bins-1]
    """
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("输入必须是 (N, 3) 的 NumPy 数组")

    N = points.shape[0]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    geom_labels = np.zeros(N, dtype=np.int64)
    cur_vals = np.zeros(N, dtype=np.float32)

    pts_np = np.asarray(pcd.points)
    for i in range(N):
        _, idxs, _ = kdtree.search_knn_vector_3d(pcd.points[i], max(3, int(k)))
        neigh = pts_np[idxs, :]
        mean = np.mean(neigh, axis=0)
        cov = np.cov(neigh - mean, rowvar=False)
        evals, _ = np.linalg.eigh(cov)
        evals = np.sort(evals)[::-1]
        l1, l2, l3 = evals
        if l1 <= 1e-12:
            l1 = 1e-12
        linearity = (l1 - l2) / l1
        planarity = (l2 - l3) / l1
        curvature = l3 / max(l1 + l2 + l3, 1e-12)
        cur_vals[i] = np.clip(curvature, 0.0, 1.0)
        if planarity > threshold_plane:
            geom_labels[i] = 0
        elif linearity > threshold_edge:
            geom_labels[i] = 1
        else:
            geom_labels[i] = 2

    # 曲率分桶
    edges = np.linspace(0.0, 1.0, curvature_bins + 1, dtype=np.float32)
    curvature_labels = np.clip(np.digitize(cur_vals, edges, right=True) - 1, 0, curvature_bins - 1)
    return {"geom_labels": geom_labels, "curvature_labels": curvature_labels}
