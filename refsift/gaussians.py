"""Gaussian parameter initialization, optimization and density control."""

import torch
from torch import Tensor
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors


def knn(x: Tensor, K: int = 4) -> Tensor:
    x_np = x.cpu().numpy()
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(x_np)
    distances, _ = model.kneighbors(x_np)
    return torch.from_numpy(distances).to(x)


def rgb_to_sh(rgb: Tensor) -> Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def normalized_quat_to_rotmat(quat: Tensor) -> Tensor:
    assert quat.shape[-1] == 4, quat.shape
    w, x, y, z = torch.unbind(quat, dim=-1)
    mat = torch.stack(
        [
            1 - 2 * (y**2 + z**2),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x**2 + z**2),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x**2 + y**2),
        ],
        dim=-1,
    )
    return mat.reshape(quat.shape[:-1] + (3, 3))


class Gaussians:
    def __init__(self, scene, device):
        self.device, self.scene_scale = device, scene.scale
        points = torch.from_numpy(scene.xyz).float()
        rgb = torch.from_numpy(scene.rgb / 255.0).float()
        count = len(points)
        distance = (knn(points, 4)[:, 1:].square().mean(-1)).sqrt().clamp_min(1e-8)
        colors = torch.zeros(count, 16, 3)
        colors[:, 0] = rgb_to_sh(rgb)
        params = [
            ("means3d", points, 1.6e-4 * scene.scale),
            ("scales", distance.log()[:, None].repeat(1, 3), 5e-3),
            ("quats", torch.rand(count, 4), 1e-3),
            ("opacities", torch.logit(torch.full((count,), 0.1)), 5e-2),
            ("sh0", colors[:, :1], 2.5e-3),
            ("shN", colors[:, 1:], 2.5e-3 / 20),
            ("adjust_k", torch.ones_like(colors[:, :1]), 2.5e-3),
            ("adjust_b", torch.zeros_like(colors[:, :1]), 2.5e-3),
            ("trust_logit", torch.logit(torch.full((count, 1), 0.95)), 0.01),
        ]
        self.splats = torch.nn.ParameterDict({n: torch.nn.Parameter(v) for n, v, _ in params}).to(
            device
        )
        self.optimizers = [
            torch.optim.Adam([{"params": self.splats[n], "lr": lr, "name": n}], eps=1e-15)
            for n, _, lr in params
        ]
        self.running_stats = {
            "grad2d": torch.zeros(count, device=device),
            "count": torch.zeros(count, device=device, dtype=torch.int),
        }

    @torch.no_grad()
    def accumulate(self, info):
        gradients = info["means2d"].grad.clone()
        gradients[..., 0] *= info["width"] / 2
        gradients[..., 1] *= info["height"] / 2
        visible = info["radii"] > 0
        ids = torch.where(visible)[1]
        self.running_stats["grad2d"].index_add_(0, ids, gradients[visible].norm(dim=-1))
        self.running_stats["count"].index_add_(0, ids, torch.ones_like(ids).int())

    @torch.no_grad()
    def refine(self, step):
        if step > 500 and step % 100 == 0:
            high = (
                self.running_stats["grad2d"] / self.running_stats["count"].clamp_min(1) >= 0.0002
            )
            small = self.splats["scales"].exp().amax(-1) <= 0.01 * self.scene_scale
            duplicate = high & small
            self.refine_duplicate(duplicate)
            split = torch.cat([high & ~small, duplicate.new_zeros(duplicate.sum().item())])
            self.refine_split(split)
            prune = self.splats["opacities"].sigmoid() < 0.005
            if step > 3000:
                prune |= self.splats["scales"].exp().amax(-1) > 0.1 * self.scene_scale
            self.refine_keep(~prune)
            for stat in self.running_stats.values():
                stat.zero_()
        if step % 3000 == 0:
            self.reset_opa(0.01)

    @torch.no_grad()
    def reset_opa(self, value: float = 0.01):
        """Utility function to reset opacities."""
        opacities = torch.clamp(
            self.splats["opacities"], max=torch.logit(torch.tensor(value)).item()
        )
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                if param_group["name"] != "opacities":
                    continue
                p = param_group["params"][0]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = torch.zeros_like(p_state[key])
                p_new = torch.nn.Parameter(opacities)
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[param_group["name"]] = p_new
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_split(self, mask: Tensor):
        """Utility function to grow GSs."""
        device = self.device

        sel = torch.where(mask)[0]
        rest = torch.where(~mask)[0]

        scales = torch.exp(self.splats["scales"][sel])  # [N, 3]
        quats = F.normalize(self.splats["quats"][sel], dim=-1)  # [N, 4]
        rotmats = normalized_quat_to_rotmat(quats)  # [N, 3, 3]
        samples = torch.einsum(
            "nij,nj,bnj->bni",
            rotmats,
            scales,
            torch.randn(2, len(scales), 3, device=device),
        )  # [2, N, 3]

        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                # create new params
                if name == "means3d":
                    p_split = (p[sel] + samples).reshape(-1, 3)  # [2N, 3]
                elif name == "scales":
                    p_split = torch.log(scales / 1.6).repeat(2, 1)  # [2N, 3]
                else:
                    repeats = [2] + [1] * (p.dim() - 1)
                    p_split = p[sel].repeat(repeats)
                p_new = torch.cat([p[rest], p_split])
                p_new = torch.nn.Parameter(p_new)
                # update optimizer
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key == "step":
                        continue
                    v = p_state[key]
                    # new params are assigned with zero optimizer states
                    v_split = torch.zeros((2 * len(sel), *v.shape[1:]), device=device)
                    p_state[key] = torch.cat([v[rest], v_split])
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            if v is None:
                continue
            repeats = [2] + [1] * (v.dim() - 1)
            v_new = v[sel].repeat(repeats)
            self.running_stats[k] = torch.cat((v[rest], v_new))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_duplicate(self, mask: Tensor):
        """Utility function to duplicate GSs."""
        sel = torch.where(mask)[0]
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        # new params are assigned with zero optimizer states
                        v = p_state[key]
                        v_new = torch.zeros((len(sel), *v.shape[1:]), device=self.device)
                        p_state[key] = torch.cat([v, v_new])
                p_new = torch.nn.Parameter(torch.cat([p, p[sel]]))
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            self.running_stats[k] = torch.cat((v, v[sel]))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_keep(self, mask: Tensor):
        """Utility function to prune GSs."""
        sel = torch.where(mask)[0]
        for optimizer in self.optimizers:
            for i, param_group in enumerate(optimizer.param_groups):
                p = param_group["params"][0]
                name = param_group["name"]
                p_state = optimizer.state[p]
                del optimizer.state[p]
                for key in p_state.keys():
                    if key != "step":
                        p_state[key] = p_state[key][sel]
                p_new = torch.nn.Parameter(p[sel])
                optimizer.param_groups[i]["params"] = [p_new]
                optimizer.state[p_new] = p_state
                self.splats[name] = p_new
        for k, v in self.running_stats.items():
            self.running_stats[k] = v[sel]
        torch.cuda.empty_cache()
