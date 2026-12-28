"""Scene surface from depth cameras for the whole-robot plan check: every visible surface that is neither the robot nor a task object,
as oriented points kept across steps (what the arm hides now but was seen before stays), and the signed distance to them."""

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

def back_project(depth, intrinsic, extrinsic):
    """(H, W, 3) world points of an upright depth image."""
    v, u = np.indices(depth.shape)
    camera = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(intrinsic).T * depth[..., None]
    return camera @ extrinsic[:3, :3].T + extrinsic[:3, 3]

def surface_normals(points, eye):
    """Unit normals of a (H, W, 3) point image from its neighbours, facing the camera; the smaller of the two one-sided differences
    keeps them on one surface at depth edges."""
    def slope(axis):
        ahead, behind = np.zeros_like(points), np.zeros_like(points)
        step = np.diff(points, axis=axis)
        front, back = [slice(None)] * 2, [slice(None)] * 2
        front[axis], back[axis] = slice(0, -1), slice(1, None)
        ahead[tuple(front)], behind[tuple(back)] = step, step
        size = lambda d: np.where((d == 0).all(-1), np.inf, np.linalg.norm(d, axis=-1))
        return np.where((size(ahead) <= size(behind))[..., None], ahead, behind)
    normal = np.cross(slope(0), slope(1))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-12
    return normal * np.where(((eye - points) * normal).sum(-1) < 0, -1, 1)[..., None]

class Scene:
    def __init__(self, cameras=("agentview", "backview"), low=(-0.5, -0.5, -0.02), high=(0.5, 0.5, 1.6), robot_margin=0.02, behind=0.02, spacing=0.005, deepest=0.03):
        self.cameras, self.low, self.high = cameras, np.array(low), np.array(high)
        self.robot_margin, self.behind, self.spacing, self.deepest = robot_margin, behind, spacing, deepest
        self.points, self.normals = np.zeros((0, 3)), np.zeros((0, 3))

    @staticmethod
    def _past(points, view, slack):
        """Which points a camera sees past: in its image, not behind the robot, and nearer than the surface by more than `slack`."""
        depth, intrinsic, extrinsic, own = view
        local = (points - extrinsic[:3, 3]) @ extrinsic[:3, :3]
        pixel = local @ intrinsic.T
        u, v = (pixel[:, :2] / np.where(pixel[:, 2:] == 0, 1e-9, pixel[:, 2:])).round().astype(int).T
        seen = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0]) & (local[:, 2] > 0)
        seen[seen] = ~own[v[seen], u[seen]] & (depth[v[seen], u[seen]] - local[seen, 2] > slack)
        return seen

    def update(self, observation, spheres):
        """Fuse the current depth images. The robot's own pixels are dropped by its silhouette (its model drawn at the current joint
        angles, which a real robot has too) and, for edge pixels, by closeness to `spheres` (rows of center, radius covering it now)."""
        robot, fresh, normals, hidden = cKDTree(spheres[:, :3]), [], [], np.ones(len(self.points), bool)
        self.views = []
        for camera in self.cameras:
            depth = np.asarray(observation[f"{camera}_depth"], float)[::-1, :, 0]
            intrinsic, extrinsic = np.asarray(observation[f"{camera}_intrinsic"], float), np.asarray(observation[f"{camera}_extrinsic"], float)
            target = binary_dilation(np.asarray(observation[f"{camera}_target_mask"])[::-1].astype(bool), iterations=3)
            world = back_project(depth, intrinsic, extrinsic)
            normal = surface_normals(world, extrinsic[:3, 3])
            inside = ((world > self.low) & (world < self.high)).all(-1)
            own = binary_dilation(np.asarray(observation[f"{camera}_robot_mask"])[::-1].astype(bool), iterations=3)
            gap, index = robot.query(world[inside], k=np.arange(1, min(12, len(spheres)) + 1))
            own[inside] |= (gap - spheres[index, 3] < self.robot_margin).any(1)
            keep = inside & ~own & ~target
            fresh.append(world[keep]), normals.append(normal[keep])
            self.views.append((depth, intrinsic, extrinsic, own))
            hidden &= ~self._past(self.points, self.views[-1], self.behind)  # forget points a camera now looks straight through
        points, normals = np.concatenate([self.points[hidden], *fresh]), np.concatenate([self.normals[hidden], *normals])
        first = np.unique(np.floor(points[::-1] / self.spacing).astype(int), axis=0, return_index=True)[1]  # newest point of each cell
        self.points, self.normals = points[::-1][first], normals[::-1][first]
        self.tree = cKDTree(self.points)

    def __call__(self, points, k=6):
        """Signed distance to the surface and its gradient. Inside means just under it: every one of the k nearest surface points faces
        away and no camera sees past the point (a plan cannot get deeper than `deepest` without crossing that layer first)."""
        distance, index = self.tree.query(points, k=k)
        offset = points[:, None] - self.points[index]
        inside = ((offset * self.normals[index]).sum(-1) < 0).all(1) & (distance[:, 0] < self.deepest)
        inside[inside] = ~np.any([self._past(points[inside], view, 0.0) for view in self.views], axis=0)
        gradient = offset[:, 0] / (distance[:, :1] + 1e-9)
        gradient = np.where(distance[:, :1] < 1e-3, self.normals[index[:, 0]], np.where(inside[:, None], -gradient, gradient))
        return np.where(inside, -distance[:, 0], distance[:, 0]), gradient
