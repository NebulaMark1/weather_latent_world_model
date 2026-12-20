"""Controlled candidate library for P2.3A Oracle Gap diagnostics."""

from __future__ import annotations

from .multiscale_noise import SpatialNoiseConfig


def build_candidate_library() -> list[dict]:
    candidates: list[dict] = [
        {
            "name": "independent",
            "family": "independent",
            "weights": {"independent": 1.0, "finite": {}, "global_shared": 0.0},
            "spatial_rho": None,
            "aliases": [],
        },
        *[
            {
                "name": f"global_rho{rho:g}",
                "family": "global",
                "weights": {
                    "independent": 1.0 - rho,
                    "finite": {},
                    "global_shared": rho,
                },
                "spatial_rho": None,
                "aliases": [],
            }
            for rho in (0.25, 0.3, 0.5)
        ],
        *[
            {
                "name": f"spatial_l{length:g}_rho{rho:g}",
                "family": "spatial",
                "weights": {
                    "independent": 1.0 - rho,
                    "finite": {f"{length:g}": rho},
                    "global_shared": 0.0,
                },
                "spatial_rho": rho,
                "aliases": (
                    ["P22_M1_regional_l20_rho0.5"]
                    if length == 20 and rho == 0.5
                    else []
                ),
            }
            for length in (4, 8, 12, 16, 20, 24, 32, 64)
            for rho in (0.25, 0.5, 0.75)
        ],
        {
            "name": "P22_M1_joint_l16_rho0.625",
            "family": "P22_M1_joint",
            "weights": {
                "independent": 0.375,
                "finite": {"16": 0.625},
                "global_shared": 0.0,
            },
            "spatial_rho": None,
            "aliases": ["P22_M1_joint"],
            "always_include": True,
        },
        {
            "name": "P22_M2_ind16_global",
            "family": "P22_M2",
            "weights": {
                "independent": 0.425,
                "finite": {"16": 0.55},
                "global_shared": 0.025,
            },
            "spatial_rho": None,
            "aliases": ["P22_M2"],
            "always_include": True,
        },
        {
            "name": "P22_M3_ind16_l64",
            "family": "P22_M3",
            "weights": {
                "independent": 0.475,
                "finite": {"16": 0.45, "64": 0.075},
                "global_shared": 0.0,
            },
            "spatial_rho": None,
            "aliases": ["P22_M3"],
            "always_include": True,
        },
        {
            "name": "P22_M5_regional",
            "family": "P22_M5",
            "weights": {
                "independent": 0.275,
                "finite": {"4": 0.35, "16": 0.275, "64": 0.0},
                "global_shared": 0.1,
            },
            "spatial_rho": None,
            "aliases": ["P22_M5_regional"],
            "always_include": True,
        },
        {
            "name": "P22_M5_joint",
            "family": "P22_M5",
            "weights": {
                "independent": 0.3,
                "finite": {"4": 0.3, "16": 0.3, "64": 0.05},
                "global_shared": 0.05,
            },
            "spatial_rho": None,
            "aliases": ["P22_M5_joint"],
            "always_include": True,
        },
    ]
    for candidate in candidates:
        candidate.setdefault("always_include", False)
        candidate["family_components"] = (
            []
        )
    return candidates


def candidate_config(candidate: dict) -> SpatialNoiseConfig:
    return SpatialNoiseConfig.from_dict(candidate["weights"])


def subset_for_spatial_rhos(
    candidates: list[dict],
    rhos: tuple[float, ...],
) -> list[dict]:
    selected = []
    for candidate in candidates:
        if candidate["family"] != "spatial":
            selected.append(candidate)
        elif float(candidate["spatial_rho"]) in rhos:
            selected.append(candidate)
    return selected
