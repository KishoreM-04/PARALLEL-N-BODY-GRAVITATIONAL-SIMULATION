"""Procedural 3D-shaded planetary and stellar RGBA sprite generator for Matplotlib."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

# Base palette definitions (RGB in [0, 1])
_PLANET_COLORS = {
    "mercury": ((0.55, 0.53, 0.50), (0.35, 0.33, 0.31), (0.72, 0.70, 0.66)),
    "venus": ((0.92, 0.76, 0.48), (0.78, 0.56, 0.30), (0.98, 0.88, 0.65)),
    "earth": ((0.10, 0.38, 0.78), (0.16, 0.58, 0.32), (0.45, 0.80, 0.98)),
    "mars": ((0.80, 0.34, 0.18), (0.56, 0.21, 0.11), (0.94, 0.56, 0.36)),
    "jupiter": ((0.86, 0.74, 0.58), (0.68, 0.44, 0.28), (0.95, 0.88, 0.76)),
    "saturn": ((0.90, 0.80, 0.58), (0.74, 0.62, 0.42), (0.96, 0.90, 0.72)),
    "uranus": ((0.48, 0.84, 0.88), (0.32, 0.68, 0.76), (0.74, 0.95, 0.98)),
    "neptune": ((0.16, 0.36, 0.86), (0.10, 0.22, 0.62), (0.42, 0.68, 0.98)),
    "ice_dwarf": ((0.72, 0.82, 0.92), (0.50, 0.60, 0.72), (0.90, 0.96, 1.00)),
    "asteroid": ((0.48, 0.46, 0.44), (0.30, 0.28, 0.27), (0.64, 0.62, 0.58)),
}


@lru_cache(maxsize=256)
def get_planet_sprite(archetype: str, light_angle_bin: int = 0, size_px: int = 72) -> np.ndarray:
    """Return an RGBA float32 array (H, W, 4) of a realistic 3D-shaded star or planet.

    `light_angle_bin` quantizes the Sun direction into 24 bins (every 15 degrees) for fast caching.
    """
    has_ring = archetype in ("saturn", "uranus")
    w = int(size_px * (1.75 if has_ring else 1.15))
    h = int(size_px * 1.15)
    # Ensure odd/even symmetry
    xs = np.linspace(-w / size_px, w / size_px, w, dtype=np.float32)
    ys = np.linspace(-h / size_px, h / size_px, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    # Sphere radius = 0.72 in normalized coords (leaves room for corona/rings)
    r_sphere = 0.68 if has_ring else 0.76
    sx = gx / r_sphere
    sy = gy / r_sphere
    r2 = sx * sx + sy * sy
    r = np.sqrt(r2)

    img = np.zeros((h, w, 4), dtype=np.float32)

    if archetype == "sun":
        # Radiant photosphere + multi-band solar corona
        rn = r * 0.95
        corona = np.exp(-rn * 2.6) * 0.65 + np.exp(-rn * 6.5) * 0.45
        photosphere = np.clip((1.0 - rn) * 4.5, 0.0, 1.0)
        gran = 0.06 * np.sin(sx * 18.0) * np.cos(sy * 18.0)
        core = np.clip(1.0 - rn * 1.15 + gran, 0.0, 1.0)

        img[..., 0] = np.clip(1.0 * corona + 1.0 * core, 0.0, 1.0)
        img[..., 1] = np.clip(0.55 * corona + 0.88 * (core**0.85), 0.0, 1.0)
        img[..., 2] = np.clip(0.12 * corona + 0.55 * (core**2.2), 0.0, 1.0)
        alpha = np.clip(np.maximum(photosphere, corona * 0.85), 0.0, 1.0)
        alpha[rn > 1.38] = 0.0
        img[..., 3] = alpha
        return img

    # Light direction vector toward Sun
    theta = (light_angle_bin % 24) * (2.0 * np.pi / 24.0)
    lx, ly, lz = float(np.cos(theta)), float(np.sin(theta)), 0.48
    lnorm = np.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / lnorm, ly / lnorm, lz / lnorm

    # Sphere normal & surface texture
    inside = r2 <= 1.0
    nz = np.zeros_like(r2)
    nz[inside] = np.sqrt(np.maximum(0.0, 1.0 - r2[inside]))

    # Texture coordinates
    c1, c2, rim_col = _PLANET_COLORS.get(archetype, _PLANET_COLORS["asteroid"])
    tex = np.zeros((h, w, 3), dtype=np.float32)
    tex[..., 0], tex[..., 1], tex[..., 2] = c1[0], c1[1], c1[2]

    if archetype in ("jupiter", "saturn", "uranus", "neptune", "venus"):
        freq = 13.0 if archetype == "jupiter" else (10.0 if archetype == "saturn" else 7.0)
        band = 0.5 + 0.5 * np.sin(sy * freq + 0.4 * np.cos(sx * 3.5))
        if archetype == "jupiter":
            # Subtle Great Red Spot
            spot = np.exp(-(((sx - 0.25) / 0.18) ** 2 + ((sy + 0.26) / 0.11) ** 2))
            for ch in range(3):
                tex[..., ch] = c1[ch] * (1.0 - 0.55 * band) + c2[ch] * (0.55 * band)
            tex[..., 0] = np.clip(tex[..., 0] + 0.22 * spot, 0.0, 1.0)
            tex[..., 1] = np.clip(tex[..., 1] - 0.10 * spot, 0.0, 1.0)
        else:
            for ch in range(3):
                tex[..., ch] = c1[ch] * (1.0 - 0.42 * band) + c2[ch] * (0.42 * band)
    elif archetype == "earth":
        # Procedural continents + oceans + polar ice + wispy clouds
        land_noise = (
            np.sin(sx * 4.8 + 0.6) * np.cos(sy * 4.2 - 0.3)
            + 0.55 * np.sin(sx * 9.5 - sy * 6.5)
        )
        land = np.clip((land_noise - 0.12) * 3.0, 0.0, 1.0)
        polar = np.clip((np.abs(sy) - 0.78) * 6.0, 0.0, 1.0)
        clouds = np.clip((np.sin(sx * 7.0 + sy * 5.0) * np.cos(sy * 8.0) - 0.32) * 2.5, 0.0, 0.65)
        for ch in range(3):
            tex[..., ch] = c1[ch] * (1.0 - land) + c2[ch] * land
            tex[..., ch] = tex[..., ch] * (1.0 - polar) + 0.94 * polar
            tex[..., ch] = tex[..., ch] * (1.0 - clouds) + 0.96 * clouds
    else:
        # Rocky / cratered surface (mercury, mars, asteroid, ice_dwarf)
        crater = 0.5 + 0.5 * np.sin(sx * 11.0 + np.cos(sy * 9.0)) * np.cos(sy * 10.0)
        for ch in range(3):
            tex[..., ch] = c1[ch] * (1.0 - 0.45 * crater) + c2[ch] * (0.45 * crater)
        if archetype == "mars":
            polar = np.clip((np.abs(sy) - 0.84) * 7.0, 0.0, 1.0)
            for ch in range(3):
                tex[..., ch] = tex[..., ch] * (1.0 - polar) + 0.95 * polar

    # Lambertian diffuse + soft ambient + Fresnel atmospheric rim
    ndotl = np.clip(sx * lx + sy * ly + nz * lz, 0.0, 1.0)
    diffuse = 0.11 + 0.95 * (ndotl**0.85)
    fresnel = np.where(inside, (1.0 - nz) ** 2.6 * (0.25 + 0.75 * ndotl), 0.0)

    sphere_rgb = tex * diffuse[..., None]
    for ch in range(3):
        sphere_rgb[..., ch] = np.clip(sphere_rgb[..., ch] + rim_col[ch] * fresnel * 0.65, 0.0, 1.0)

    # Anti-aliased sphere edge
    sphere_alpha = np.clip((1.0 - r) * (r_sphere * size_px * 0.45), 0.0, 1.0)

    if not has_ring:
        # Subtle outer atmospheric halo
        halo = np.exp(-np.maximum(0.0, r - 0.95) * 6.0) * 0.18 * (0.3 + 0.7 * np.clip(sx * lx + sy * ly, 0.0, 1.0))
        halo[inside] = 0.0
        for ch in range(3):
            img[..., ch] = np.where(inside, sphere_rgb[..., ch], rim_col[ch])
        img[..., 3] = np.clip(np.maximum(sphere_alpha, halo), 0.0, 1.0)
        return img

    # 3D Tilted Planetary Ring (Saturn / Uranus)
    tilt = 0.34 if archetype == "saturn" else 0.75
    rot_ang = -0.32 if archetype == "saturn" else 0.85
    ca, sa = float(np.cos(rot_ang)), float(np.sin(rot_ang))
    rx = sx * ca - sy * sa
    ry = (sx * sa + sy * ca) / max(tilt, 0.18)
    ring_r = np.sqrt(rx * rx + ry * ry)

    in_ring = (ring_r >= 1.22) & (ring_r <= 2.15)
    # Cassini division dark gap around r ~ 1.72
    cassini = 1.0 - 0.75 * np.exp(-((ring_r - 1.72) / 0.05) ** 2)
    ring_band = 0.65 + 0.35 * np.sin(ring_r * 24.0)
    ring_alpha = np.where(in_ring, 0.62 * cassini * ring_band, 0.0)
    if archetype == "uranus":
        ring_alpha *= 0.42
    ring_col = np.array([0.88, 0.80, 0.62] if archetype == "saturn" else [0.68, 0.90, 0.94], dtype=np.float32)
    ring_lit = ring_col[None, None, :] * (0.65 + 0.35 * np.clip(rx * lx + ry * ly, 0.0, 1.0))[..., None]

    # Back half of ring (ry < 0) drawn behind planet; front half (ry >= 0) drawn in front
    back_ring = in_ring & (ry < 0.0)
    front_ring = in_ring & (ry >= 0.0)

    # Start with back ring
    img[..., :3] = np.where(back_ring[..., None], ring_lit, 0.0)
    img[..., 3] = np.where(back_ring, ring_alpha, 0.0)

    # Composite planet sphere over back ring
    sa_exp = sphere_alpha[..., None]
    img[..., :3] = sphere_rgb * sa_exp + img[..., :3] * (1.0 - sa_exp)
    img[..., 3] = np.clip(sphere_alpha + img[..., 3] * (1.0 - sphere_alpha), 0.0, 1.0)

    # Composite front ring over planet sphere
    fa_exp = np.where(front_ring, ring_alpha, 0.0)[..., None]
    img[..., :3] = ring_lit * fa_exp + img[..., :3] * (1.0 - fa_exp)
    img[..., 3] = np.clip(np.where(front_ring, ring_alpha, 0.0) + img[..., 3] * (1.0 - np.where(front_ring, ring_alpha, 0.0)), 0.0, 1.0)
    return img
