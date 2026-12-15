"""Registered cameras and separated observation, reference and evaluation splits."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .normalize import (
    align_principle_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)


@dataclass
class View:
    name: str
    pose: np.ndarray
    K: np.ndarray
    image: Path
    size: tuple
    warp: tuple | None = None
    reference: Path | None = None

    def pixels(self, device, reference=False):
        path = self.reference if reference else self.image
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        if self.warp is not None:
            mx, my, (x, y, w, h) = self.warp
            # Preserve the fractional bilinear samples used for paired supervision.
            if reference:
                rgb = rgb.astype(np.float32)
            rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)[y : y + h, x : x + w]
        if rgb.shape[:2] != self.size[::-1]:
            raise ValueError(f"Image dimensions disagree with camera for {path}")
        if reference:
            # The original paired loader normalizes on the CPU before transfer.
            return torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32) / 255.0).to(device)[None]
        return torch.from_numpy(np.ascontiguousarray(rgb)).float().to(device)[None] / 255

    def camera(self, device):
        return (
            torch.as_tensor(self.pose, dtype=torch.float32, device=device)[None],
            torch.as_tensor(self.K, dtype=torch.float32, device=device)[None],
            *self.size,
        )


class Scene:
    def __init__(self, views, train, test, refs, xyz, rgb, normalization_ids):
        if not train or not test:
            raise ValueError("Provide at least one training view and one held-out view.")
        self.views, self.train, self.test, self.refs = views, train, test, refs
        poses = np.stack([v.pose for v in views])
        t1 = similarity_from_cameras(poses[normalization_ids])
        poses, xyz = transform_cameras(t1, poses), transform_points(t1, xyz)
        t2 = align_principle_axes(xyz)
        poses = transform_cameras(t2, poses)
        self.xyz = transform_points(t2, xyz).astype(np.float32)
        self.rgb = rgb
        for view, pose in zip(views, poses):
            view.pose = pose.astype(np.float32)
        centers = poses[normalization_ids, :3, 3]
        self.scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max()) * 1.1


def handheld(root):
    records = json.loads((root / "manifest.json").read_text())["frames"]
    roles = {"low": [], "test": [], "reference": []}
    views = []
    for i, frame in enumerate(records):
        role = frame["role"]
        roles[role].append(i)
        views.append(
            View(
                frame["name"],
                np.asarray(frame["camtoworld"], np.float32),
                np.asarray(frame["K"], np.float32),
                root / frame["image_path"],
                (frame["width"], frame["height"]),
            )
        )
    if not roles["reference"]:
        raise ValueError("Provide separately registered reference views.")
    with np.load(root / "initial_points.npz", allow_pickle=False) as points:
        return Scene(
            views,
            roles["low"],
            roles["test"],
            roles["reference"],
            points["xyz"].astype(np.float32),
            points["rgb"],
            roles["low"],
        )


def image_map(folder):
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return {
        p.relative_to(folder).with_suffix("").as_posix().casefold(): p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    }


def calibration(cam, size, factor):
    width, height = size
    K = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], dtype=float)
    # The image pyramid uses integer COLMAP dimensions before scaling to the
    # observed raster. Odd original dimensions affect the principal point.
    K[:2] /= factor
    K[0] *= width / (cam.width // factor)
    K[1] *= height / (cam.height // factor)
    kind = cam.camera_type
    if kind in (0, 1):
        return K, None, size
    if kind == 2:
        distortion = [cam.k1, 0, 0, 0]
    elif kind == 3:
        distortion = [cam.k1, cam.k2, 0, 0]
    elif kind == 4:
        distortion = [cam.k1, cam.k2, cam.p1, cam.p2]
    elif kind == 5:
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        gx, gy = np.meshgrid(
            np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
        )
        x, y = (gx - cx) / fx, (gy - cy) / fy
        theta = np.sqrt(x * x + y * y)
        radius = 1 + cam.k1 * theta**2 + cam.k2 * theta**4 + cam.k3 * theta**6 + cam.k4 * theta**8
        mx, my = (fx * x * radius + width // 2).astype(np.float32), (
            fy * y * radius + height // 2
        ).astype(np.float32)
        yy, xx = np.nonzero((mx > 0) & (my > 0) & (mx < width - 1) & (my < height - 1))
        left, top = xx.min(), yy.min()
        size = (xx.max() - left + 1, yy.max() - top + 1)
        K[:2, 2] -= [left, top]
        return K, (mx, my, (left, top, *size)), size
    else:
        raise ValueError(f"Camera model {kind} requires input undistortion.")
    distortion = np.array(distortion, np.float32)
    original = K
    K, roi = cv2.getOptimalNewCameraMatrix(original, distortion, size, 0)
    mx, my = cv2.initUndistortRectifyMap(original, distortion, None, K, size, cv2.CV_32FC1)
    return K, (mx, my, roi), tuple(roi[2:])


def paired(root, cfg, reference_dir):
    from pycolmap import SceneManager

    lom = cfg.dataset == "lom"
    sparse = root / ("colmap_sparse" if lom else "sparse")
    model = SceneManager(str(sparse / "0" if (sparse / "0").is_dir() else sparse),
                         image_path=str(root / cfg.observation_dir))
    model.load_cameras()
    model.load_images()
    model.load_points3D()
    images = {im.name: im for im in model.images.values()}
    if lom:

        def names(split):
            frames = json.loads((root / f"transforms_{split}.json").read_text())["frames"]
            return [
                Path(f["file_path"]).relative_to("low" if split == "train" else "high").as_posix()
                for f in frames
            ]

        train_names, test_names = names("train"), names("test")
        order = train_names + test_names
        train = list(range(len(train_names)))
        test = list(range(len(train), len(order)))
        dark, clean = root / cfg.observation_dir, root / "high"
    else:
        order = sorted(images)
        test = list(range(0, len(order), 8))
        train = [i for i in range(len(order)) if i % 8]
        dark, clean = root / cfg.observation_dir, root / cfg.evaluation_dir
    if set(order[i] for i in train) & set(order[i] for i in test):
        raise ValueError("Training and evaluation camera names overlap.")
    observed, evaluated = image_map(dark), image_map(clean)
    references = image_map(root / reference_dir) if reference_dir is not None else {}
    views, cameras = [], {}
    for i, name in enumerate(order):
        im = images[name]
        key = Path(name).with_suffix("").as_posix().casefold()
        training = i in train
        path = (observed if training else evaluated)[key]
        if im.camera_id not in cameras:
            with Image.open(path) as image:
                cameras[im.camera_id] = calibration(
                    model.cameras[im.camera_id], image.size, cfg.data_factor
                )
        K, warp, size = cameras[im.camera_id]
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = im.R(), im.tvec
        views.append(
            View(
                name,
                np.linalg.inv(w2c),
                K,
                path,
                size,
                warp,
                references.get(key) if training else None,
            )
        )
        if reference_dir is not None and training and views[-1].reference is None:
            raise FileNotFoundError(
                f"Missing paired reference for {name} in {root/reference_dir}"
            )
    return Scene(
        views,
        train,
        test,
        [],
        model.points3D.astype(np.float32),
        model.point3D_colors,
        list(range(len(order))),
    )
