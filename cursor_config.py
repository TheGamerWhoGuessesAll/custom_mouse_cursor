import json
import os
import re
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "cursor_config.json")
USER_DEFAULT_PATH = os.path.join(BASE_DIR, "user_default.json")

HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

VALID_PATTERNS = (
    "prism",
    "quantum",
    "circuit",
    "plasma",
    "hex",
    "solid",
    "galaxy",
    "matrix_code",
    "lava",
    "radar_rings",
    "chevron_flow",
    "carbon",
    "vortex_spin",
    "holo_scan",
    "diamond_quilt",
    "voronoi_ice",
)
VALID_OUTSIDE_EFFECTS = ("none", "quantum_loops", "prism_aura", "soft_glow", "spark_orbit", "electric_arcs", "celestial_cosmos")
VALID_ADDONS = (
    "quantum_gears",
    "quantum_tesseract",
    "astral_astrolabe",
    "void_sigil",
    "plasma_wings",
    "shrine_torii",
    "graviton_vortex",
    "chrono_pendulum",
    "dna_helix",
    "orbital_satellites",
    "aurora_ribbon",
    "lightning_tesla",
    "lotus_mandala",
    "radar_sweep",
    "frost_crystal",
    "phoenix_plume",
    "hex_shield",
    "musical_eq",
    "atom_nucleus",
    "eclipse_corona",
)
VALID_BORDER_STYLES = (
    "classic",
    "prism_refract",
    "flames",
    "slashes",
    "dismantle",
    "lightning",
    "thorns",
    "crystals",
    "runes",
    "plasma_beads",
    "sawtooth",
    "drip",
    "double_rail",
    "prism_wave",
    "hypercube_4d",
    "experimental_mirror",
    "experimental_mirror_v2",
    "experimental_mirror_v3",
    "experimental_photo",
    "replica_mirror",
    "event_horizon",
)
VALID_TRAIL_STYLES = (
    "laser",
    "solid",
    "particles",
    "comet",
    "lightning",
    "dna",
    "rainbow",
    "stardust",
    "rings",
    "diamonds",
    "matrix",
    "fireflies",
    "vortex",
    "flame",
    "frost",
    "heartbeat",
    "chevrons",
    "constellation",
    "bubbles",
    "double_rail",
    "glitch",
    "ribbon_wave",
    "confetti",
    "dismantle_slash",
    "prism_beam",
    "hypercube_trail",
    "event_horizon_wake",
    "none",
)
VALID_RIPPLE_STYLES = (
    "subtle",
    "burst",
    "pulse",
    "cyber_hex",
    "sonar",
    "hexagon",
    "triangle",
    "crosshair",
    "firework",
    "vortex",
    "lightning",
    "orbit_dots",
    "pixel_burst",
    "heart",
    "star",
    "glitch",
    "petal",
    "shock_square",
    "rainbow_ring",
    "implode",
    "snowflake",
    "portal",
    "confetti_pop",
    "radar_sweep",
    "cleave_impact",
    "prism_shatter",
    "tesseract_collapse",
    "singularity_collapse",
    "none",
)


def is_standalone_shape_cfg(cfg: dict | None) -> bool:
    """True for custom-geometry presets that replace the pointer polygon and disable Pattern/Add-ons."""
    if not isinstance(cfg, dict):
        return False
    return (
        cfg.get("border_style") in ("hypercube_4d", "experimental_mirror", "experimental_mirror_v2", "experimental_mirror_v3", "experimental_photo", "replica_mirror", "event_horizon")
        or cfg.get("preset") in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube", "black_hole")
    )

DEFAULT_CONFIG: dict[str, Any] = {
    "preset": "cyber_prism",
    "primary_color": "#7b61ff",
    "secondary_color": "#00ebff",
    "border_color": "",
    "border_color_2": "",
    "border_style": "classic",
    "inside_colors": [],
    "core_color": "#ffffff",
    "body_color": "#040917",
    "pattern": "prism",
    "outside_effect": "none",
    "cursor_size": 32,
    "addons": [],
    "trail_style": "laser",
    "trail_color": "#00ebff",
    "trail_length": 0.26,
    "trail_opacity": 0.90,
    "ripple_style": "subtle",
    "ripple_color": "#00ebff",
    "ripple_right_color": "#9d6bff",
    "ripple_size": 28,
    "ripple_duration": 0.28,
    "ripple_opacity": 0.75,
    "sound_enabled": True,
    "bgm_enabled": True,
    "bgm_volume": 0.45,
    "auto_apply_cursor": True,
}

PRESETS: dict[str, dict[str, Any]] = {
    "cyber_prism": {
        "label": "Cyber Prism",
        "primary_color": "#7b61ff",
        "secondary_color": "#00ebff",
        "border_color": "#00ebff",
        "border_color_2": "#9d6bff",
        "border_style": "prism_refract",
        "inside_colors": ["#00ebff", "#7b61ff", "#ff4fd8"],
        "core_color": "#ffffff",
        "body_color": "#040917",
        "trail_color": "#00ebff",
        "ripple_color": "#00ebff",
        "ripple_right_color": "#9d6bff",
        "default_trail_style": "prism_beam",
        "default_ripple_style": "prism_shatter",
        "signature": "Holographic Chromatic Prism Refraction & Split",
    },
    "crimson_katana": {
        "label": "Crimson Katana",
        "primary_color": "#ff1744",
        "secondary_color": "#ff1744",
        "border_color": "#e8f4ff",
        "border_color_2": "#ff1744",
        "border_style": "dismantle",
        "inside_colors": ["#ff1744", "#a80024", "#ff6b6b"],
        "core_color": "#fff5f7",
        "body_color": "#1a0206",
        "trail_color": "#ff1744",
        "ripple_color": "#ff1744",
        "ripple_right_color": "#e8f4ff",
        "default_trail_style": "dismantle_slash",
        "default_ripple_style": "cleave_impact",
        "signature": "Borderless Sukuna Dismantle Slash Barrage",
    },
    "tesseract_4d": {
        "label": "4D Tesseract",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "hypercube_4d",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "Infinity-Mirror Optical Crystal 4D Hypercube (Vertex-Locked)",
    },
    "experimental_cube": {
        "label": "Experimental",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "experimental_mirror",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "6-Bounce Raytraced Optical Infinity-Mirror HyperCube",
    },
    "experimental_cube_v2": {
        "label": "Experimental 2",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "experimental_mirror_v2",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "Dark-Glass Raytraced HyperCube with Solid Mirrored Core",
    },
    "experimental_cube_v3": {
        "label": "Experimental 3",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "experimental_mirror_v3",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "True Infinity-Mirror 6-Bounce Receding Cube Lattice",
    },
    "experimental_photo": {
        "label": "Photo Cutout",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "experimental_photo",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "Static Cutout of Real HyperCube Infinity-Mirror Sculpture",
    },
    "replica_cube": {
        "label": "Replica Mirror",
        "primary_color": "#7b4dff",
        "secondary_color": "#00e5ff",
        "border_color": "#00e5ff",
        "border_color_2": "#7b4dff",
        "border_style": "replica_mirror",
        "inside_colors": ["#00e5ff", "#7b4dff", "#00ffa6", "#eefcff"],
        "core_color": "#eefcff",
        "body_color": "#030816",
        "trail_color": "#58e8ff",
        "ripple_color": "#58e8ff",
        "ripple_right_color": "#ffb49e",
        "default_trail_style": "hypercube_trail",
        "default_ripple_style": "tesseract_collapse",
        "signature": "Calibrated 6-Bounce Optical Replica of Real HyperCube Sculpture",
    },
    "black_hole": {
        "label": "Black Hole",
        "primary_color": "#ff6e1a",
        "secondary_color": "#ffd078",
        "border_color": "#ffd078",
        "border_color_2": "#ff4d00",
        "border_style": "event_horizon",
        "inside_colors": ["#fff8e8", "#ffd078", "#ff6e1a", "#08030c"],
        "core_color": "#fff8e8",
        "body_color": "#020104",
        "trail_color": "#ffbe55",
        "ripple_color": "#ffd078",
        "ripple_right_color": "#ff521b",
        "default_trail_style": "event_horizon_wake",
        "default_ripple_style": "singularity_collapse",
        "signature": "Warped Relativistic Accretion Disc & Event Horizon (Photon-Cusp Tip)",
    },
    "solar_gold": {
        "label": "Solar Gold",
        "primary_color": "#ff8800",
        "secondary_color": "#ffd700",
        "border_color": "#ff3300",
        "border_color_2": "#ffea00",
        "border_style": "classic",
        "inside_colors": ["#ffd700", "#ff8800", "#fff4b0"],
        "core_color": "#fffbe6",
        "body_color": "#1a0900",
        "trail_color": "#ffd700",
        "ripple_color": "#ffd700",
        "ripple_right_color": "#ff3300",
    },
    "emerald_matrix": {
        "label": "Emerald Matrix",
        "primary_color": "#00ff66",
        "secondary_color": "#00ff66",
        "border_color": "#b8ffdb",
        "border_color_2": "#00ff88",
        "border_style": "classic",
        "inside_colors": ["#00ff66", "#80ff00", "#00994d"],
        "core_color": "#ecfff6",
        "body_color": "#02170a",
        "trail_color": "#00ff66",
        "ripple_color": "#00ff66",
        "ripple_right_color": "#80ff00",
    },
    "phantom_violet": {
        "label": "Phantom Violet",
        "primary_color": "#ff2a85",
        "secondary_color": "#9b5de5",
        "border_color": "#ff2a85",
        "border_color_2": "#c084fc",
        "border_style": "classic",
        "inside_colors": ["#9b5de5", "#5a189a", "#d8b4fe"],
        "core_color": "#f6eeff",
        "body_color": "#0d021f",
        "trail_color": "#9b5de5",
        "ripple_color": "#ff2a85",
        "ripple_right_color": "#9b5de5",
    },
    "arctic_frost": {
        "label": "Arctic Frost",
        "primary_color": "#38bdf8",
        "secondary_color": "#00d9ff",
        "border_color": "#ffffff",
        "border_color_2": "#38bdf8",
        "border_style": "crystals",
        "inside_colors": ["#00d9ff", "#7dd3fc", "#e0f7ff"],
        "core_color": "#ffffff",
        "body_color": "#030e21",
        "trail_color": "#7dd3fc",
        "ripple_color": "#00d9ff",
        "ripple_right_color": "#ffffff",
        "signature": "Twinkling 6-Point Frost Stars",
    },
    "sakura_blade": {
        "label": "Sakura Blade",
        "primary_color": "#ff7eb6",
        "secondary_color": "#ff7eb6",
        "border_color": "#ffd6eb",
        "border_color_2": "#ffe5a3",
        "border_style": "plasma_beads",
        "inside_colors": ["#ff7eb6", "#ffd1e8", "#e03e84"],
        "core_color": "#fff5fa",
        "body_color": "#1a0514",
        "trail_color": "#ff7eb6",
        "ripple_color": "#ff7eb6",
        "ripple_right_color": "#ffd6eb",
        "signature": "Notched Drifting Sakura Blossoms",
    },
    "synthwave_84": {
        "label": "Synthwave '84",
        "primary_color": "#00f5ff",
        "secondary_color": "#ff007f",
        "border_color": "#00f5ff",
        "border_color_2": "#ff007f",
        "border_style": "double_rail",
        "inside_colors": ["#ff007f", "#9d4edd", "#ff6d00", "#00f5ff"],
        "core_color": "#fff2fa",
        "body_color": "#140328",
        "trail_color": "#ff007f",
        "ripple_color": "#ff007f",
        "ripple_right_color": "#00f5ff",
        "signature": "Outrun Sliced Retro Sun",
    },
    "toxic_venom": {
        "label": "Toxic Venom",
        "primary_color": "#9eff00",
        "secondary_color": "#9eff00",
        "border_color": "#80ff00",
        "border_color_2": "#c400ff",
        "border_style": "drip",
        "inside_colors": ["#9eff00", "#00ff44", "#eaff00"],
        "core_color": "#f6ffdb",
        "body_color": "#061202",
        "trail_color": "#9eff00",
        "ripple_color": "#9eff00",
        "ripple_right_color": "#c400ff",
        "signature": "Popping Radioactive Acid Bubbles",
    },
    "blood_moon": {
        "label": "Blood Moon",
        "primary_color": "#ff4500",
        "secondary_color": "#e60026",
        "border_color": "#ffaa00",
        "border_color_2": "#ff0033",
        "border_style": "slashes",
        "inside_colors": ["#e60026", "#7a0016", "#ff4500"],
        "core_color": "#ffebee",
        "body_color": "#160205",
        "trail_color": "#e60026",
        "ripple_color": "#e60026",
        "ripple_right_color": "#ffaa00",
        "signature": "Crimson Lunar Eclipse Crescent",
    },
    "ocean_abyss": {
        "label": "Ocean Abyss",
        "primary_color": "#0050ff",
        "secondary_color": "#00c2ff",
        "border_color": "#00ffe5",
        "border_color_2": "#e0ffff",
        "border_style": "classic",
        "inside_colors": ["#0050ff", "#00c2ff", "#00ffd5"],
        "core_color": "#e8fffc",
        "body_color": "#020b1c",
        "trail_color": "#00ffe5",
        "ripple_color": "#00c2ff",
        "ripple_right_color": "#00ffe5",
    },
    "obsidian_chrome": {
        "label": "Obsidian Chrome",
        "primary_color": "#94a3b8",
        "secondary_color": "#e2e8f0",
        "border_color": "#ffffff",
        "border_color_2": "#38bdf8",
        "border_style": "classic",
        "inside_colors": ["#e2e8f0", "#94a3b8"],
        "core_color": "#ffffff",
        "body_color": "#05070c",
        "trail_color": "#e2e8f0",
        "ripple_color": "#ffffff",
        "ripple_right_color": "#94a3b8",
    },
    "magma_forge": {
        "label": "Magma Forge",
        "primary_color": "#ff3300",
        "secondary_color": "#ff5500",
        "border_color": "#ff2a00",
        "border_color_2": "#ffbb00",
        "border_style": "flames",
        "inside_colors": ["#ff2a00", "#ff7b00", "#ffe100", "#6e0d00"],
        "core_color": "#fff8d6",
        "body_color": "#1c0500",
        "trail_color": "#ff5500",
        "ripple_color": "#ff5500",
        "ripple_right_color": "#ffe100",
        "signature": "Rising Furnace Embers",
    },
    "aurora_borealis": {
        "label": "Aurora Borealis",
        "primary_color": "#e879f9",
        "secondary_color": "#00ff99",
        "border_color": "#a8ffea",
        "border_color_2": "#e879f9",
        "border_style": "prism_wave",
        "inside_colors": ["#00ff99", "#00d9ff", "#9d4edd", "#ff4fd8"],
        "core_color": "#ebfff7",
        "body_color": "#031218",
        "trail_color": "#00ff99",
        "ripple_color": "#00ff99",
        "ripple_right_color": "#e879f9",
        "signature": "Shimmering Polar Light Curtains",
    },
    "royal_amethyst": {
        "label": "Royal Amethyst",
        "primary_color": "#ffd700",
        "secondary_color": "#9b4dff",
        "border_color": "#ffd700",
        "border_color_2": "#fff3b8",
        "border_style": "runes",
        "inside_colors": ["#9b4dff", "#d4a5ff"],
        "core_color": "#fff8dc",
        "body_color": "#11031e",
        "trail_color": "#9b4dff",
        "ripple_color": "#9b4dff",
        "ripple_right_color": "#ffd700",
        "signature": "Floating Royal Crown & Imperial Filigree",
    },
    "hyper_coral": {
        "label": "Hyper Coral",
        "primary_color": "#00f5d4",
        "secondary_color": "#ff4d6d",
        "border_color": "#00f5d4",
        "border_color_2": "#72efdd",
        "border_style": "classic",
        "inside_colors": ["#ff4d6d", "#ff8fa3", "#ff9e64"],
        "core_color": "#fff0f3",
        "body_color": "#1a050b",
        "trail_color": "#ff4d6d",
        "ripple_color": "#ff4d6d",
        "ripple_right_color": "#00f5d4",
    },
    "cyber_mint": {
        "label": "Cyber Mint",
        "primary_color": "#00c896",
        "secondary_color": "#00ffbb",
        "border_color": "#e8fff9",
        "border_color_2": "#00c896",
        "border_style": "classic",
        "inside_colors": ["#00ffbb", "#64ffda"],
        "core_color": "#ebfff9",
        "body_color": "#021712",
        "trail_color": "#00ffbb",
        "ripple_color": "#00ffbb",
        "ripple_right_color": "#e8fff9",
    },
    "celestial_nebula": {
        "label": "Celestial Nebula",
        "primary_color": "#d90429",
        "secondary_color": "#b8c6de",
        "border_color": "#f4f7ff",
        "border_color_2": "#9aa8c4",
        "border_style": "classic",
        "inside_colors": ["#d90429", "#5c0014", "#e8eefc"],
        "core_color": "#ffffff",
        "body_color": "#050409",
        "trail_color": "#d90429",
        "ripple_color": "#f4f7ff",
        "ripple_right_color": "#d90429",
        "default_outside_effect": "celestial_cosmos",
        "signature": "Avatar of Emptiness: Iron Star & Nameless Deity Sun -> Black Hole",
    },
    "desert_mirage": {
        "label": "Desert Mirage",
        "primary_color": "#00e5d4",
        "secondary_color": "#ffb703",
        "border_color": "#00e5d4",
        "border_color_2": "#ffe8a3",
        "border_style": "classic",
        "inside_colors": ["#ffb703", "#fb8500", "#e05a1e"],
        "core_color": "#fff9e6",
        "body_color": "#180d03",
        "trail_color": "#ffb703",
        "ripple_color": "#ffb703",
        "ripple_right_color": "#00e5d4",
    },
    "laser_lemon": {
        "label": "Laser Lemon",
        "primary_color": "#aaff00",
        "secondary_color": "#f5ff00",
        "border_color": "#ffffff",
        "border_color_2": "#aaff00",
        "border_style": "lightning",
        "inside_colors": ["#f5ff00", "#ccff00", "#fff9a6"],
        "core_color": "#ffffeb",
        "body_color": "#141402",
        "trail_color": "#f5ff00",
        "ripple_color": "#f5ff00",
        "ripple_right_color": "#ffffff",
        "signature": "High-Voltage Static Starbursts",
    },
    "rose_gold": {
        "label": "Rose Gold",
        "primary_color": "#ffd6a5",
        "secondary_color": "#ff99ac",
        "border_color": "#fff1e6",
        "border_color_2": "#ffd6a5",
        "border_style": "classic",
        "inside_colors": ["#ff99ac", "#ffccd5", "#f4a261"],
        "core_color": "#fff7f0",
        "body_color": "#1a0a0e",
        "trail_color": "#ff99ac",
        "ripple_color": "#ff99ac",
        "ripple_right_color": "#ffd6a5",
    },
    "void_walker": {
        "label": "Void Walker",
        "primary_color": "#00f5ff",
        "secondary_color": "#6a00f4",
        "border_color": "#00f5ff",
        "border_color_2": "#ffffff",
        "border_style": "thorns",
        "inside_colors": ["#6a00f4", "#240046", "#c77dff"],
        "core_color": "#eef7ff",
        "body_color": "#060112",
        "trail_color": "#6a00f4",
        "ripple_color": "#6a00f4",
        "ripple_right_color": "#00f5ff",
        "signature": "Inward Singularity Gravity Motes",
    },
    "imperial_jade": {
        "label": "Imperial Jade",
        "primary_color": "#ffd700",
        "secondary_color": "#00d966",
        "border_color": "#ffd700",
        "border_color_2": "#ff3b30",
        "border_style": "classic",
        "inside_colors": ["#00d966", "#52ffb8", "#007a3d"],
        "core_color": "#f2ffea",
        "body_color": "#021409",
        "trail_color": "#00d966",
        "ripple_color": "#00d966",
        "ripple_right_color": "#ffd700",
    },
    "cotton_candy": {
        "label": "Cotton Candy",
        "primary_color": "#5ce1e6",
        "secondary_color": "#ff66c4",
        "border_color": "#ffffff",
        "border_color_2": "#ff99dd",
        "border_style": "classic",
        "inside_colors": ["#ff66c4", "#5ce1e6", "#ffade1", "#a6e3ff"],
        "core_color": "#ffffff",
        "body_color": "#140821",
        "trail_color": "#ff66c4",
        "ripple_color": "#ff66c4",
        "ripple_right_color": "#5ce1e6",
    },
    "copper_spark": {
        "label": "Copper Spark",
        "primary_color": "#ffc166",
        "secondary_color": "#ff7a29",
        "border_color": "#ffb347",
        "border_color_2": "#fff0c2",
        "border_style": "sawtooth",
        "inside_colors": ["#ff7a29", "#ffc166", "#cc3f0c"],
        "core_color": "#fff5e6",
        "body_color": "#170904",
        "trail_color": "#ff7a29",
        "ripple_color": "#ff7a29",
        "ripple_right_color": "#ffc166",
        "signature": "Molten Forged Grinder Spark Shower",
    },
    "blue_inferno": {
        "label": "Blue Inferno",
        "primary_color": "#00e5ff",
        "secondary_color": "#0066ff",
        "border_color": "#0099ff",
        "border_color_2": "#ffffff",
        "border_style": "classic",
        "inside_colors": ["#0066ff", "#00e5ff", "#b8f2ff"],
        "core_color": "#ebfaff",
        "body_color": "#02071a",
        "trail_color": "#00e5ff",
        "ripple_color": "#0099ff",
        "ripple_right_color": "#ffffff",
    },
}

# Unique Theme x Outside Effect & Theme x Pattern Synergies that mutate the original effect/pattern!
THEME_SYNERGIES: dict[tuple[str, str, str], tuple[str, str]] = {
    # (preset, kind: "outside" | "pattern", value) -> (Synergy Title, Short Description)
    ("magma_forge", "outside", "spark_orbit"): ("Orbiting Meteorites", "Gems mutate into blazing meteors with fiery trails"),
    ("sakura_blade", "outside", "spark_orbit"): ("Whirling Blossom Vortex", "Gems transform into 6 fluttering sakura petals"),
    ("royal_amethyst", "outside", "spark_orbit"): ("Crown Jewel Halo", "Gems become star-cut royal jewels on a golden halo"),
    ("void_walker", "outside", "quantum_loops"): ("Event Horizon Rift", "Quantum loops warp into a pitch-black accretion lens"),
    ("arctic_frost", "outside", "electric_arcs"): ("Cryo Frost-Shatter", "Lightning freezes into crystalline dendritic ice branches"),
    ("blue_inferno", "outside", "soft_glow"): ("Supernova Plasma Corona", "Soft glow erupts into a pulsing blue-white shockwave"),
    ("toxic_venom", "outside", "soft_glow"): ("Radioactive Fallout Haze", "Halo mutates into churning toxic gas & Geiger sparks"),
    ("crimson_katana", "outside", "prism_aura"): ("Phantom Blade Afterimages", "Prism aura turns into 3 high-speed katana dash echoes"),
    ("synthwave_84", "outside", "prism_aura"): ("VHS Chromatic Glitch", "Prism aura slices into jittering 80s RGB scanline glitches"),
    ("emerald_matrix", "pattern", "matrix_code"): ("Awakened Mainframe", "Supercharged dense cipher rain with white-hot bursts"),
    ("magma_forge", "pattern", "lava"): ("Volcanic Caldera", "Superheated white-hot lava veins & magma shockwaves"),
    ("arctic_frost", "pattern", "voronoi_ice"): ("Absolute Zero Permafrost", "Diamond-cut ice facets with razor frost micro-cracks"),
    ("void_walker", "pattern", "vortex_spin"): ("Singularity Collapse", "Pitch-black devouring core with twin cyan photon rings"),
    ("blood_moon", "pattern", "galaxy"): ("Crimson Eclipse Core", "Glowing eclipsed blood moon inside swirling crimson stardust"),
    ("obsidian_chrome", "pattern", "carbon"): ("Damascus Liquid Mercury", "Carbon weave melts into rippling liquid-chrome steel"),
    ("celestial_nebula", "pattern", "galaxy"): ("Supernova Constellation", "Connected starlight constellations over pink-blue cosmic dust"),
    ("celestial_nebula", "outside", "celestial_cosmos"): ("Wrath of the Gods (Exclusive)", "Cracking Iron Star + Nameless Deity Sun collapsing into Black Hole"),
    ("celestial_nebula", "outside", "spark_orbit"): ("Solar System Orrery", "Gems evolve into miniature planets & moons on starlight orbits"),
    ("celestial_nebula", "outside", "quantum_loops"): ("Milky Way Spiral Halo", "Loops transform into starry pink-blue nebula arms with comets"),
}


def get_active_synergies(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return list of (kind, title, desc) for currently active Theme x Pattern / Effect synergies."""
    preset = cfg.get("preset", "")
    hits: list[tuple[str, str, str]] = []
    out_key = (preset, "outside", cfg.get("outside_effect", "none"))
    if out_key in THEME_SYNERGIES:
        title, desc = THEME_SYNERGIES[out_key]
        hits.append(("outside", title, desc))
    pat_key = (preset, "pattern", cfg.get("pattern", "prism"))
    if pat_key in THEME_SYNERGIES:
        title, desc = THEME_SYNERGIES[pat_key]
        hits.append(("pattern", title, desc))
    return hits


def get_theme_synergy_hints(preset: str) -> list[str]:
    """Return short user-friendly combo hints for a given theme preset."""
    hints: list[str] = []
    for (p, kind, val), (title, _desc) in THEME_SYNERGIES.items():
        if p == preset:
            label = val.replace("_", " ").title()
            hints.append(f"+ {label} -> {title}")
    return hints


CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _clean_hex(val: Any, fallback: str) -> str:
    if isinstance(val, str) and not CTRL_CHAR_RE.search(val) and HEX_COLOR_RE.match(val.strip()):
        return val.strip().lower()
    return fallback


def _clean_optional_hex(val: Any, fallback: str = "") -> str:
    if val is None:
        return fallback
    if isinstance(val, str):
        if CTRL_CHAR_RE.search(val):
            return fallback
        s = val.strip()
        if s == "":
            return ""
        if HEX_COLOR_RE.match(s):
            return s.lower()
    return fallback


def _clean_hex_list(val: Any, fallback: list[str] | None = None) -> list[str]:
    if not isinstance(val, (list, tuple)):
        return list(fallback) if fallback else []
    out: list[str] = []
    for item in val[:4]:
        if isinstance(item, str) and not CTRL_CHAR_RE.search(item) and HEX_COLOR_RE.match(item.strip()):
            out.append(item.strip().lower())
    return out


def _clean_float(val: Any, lo: float, hi: float, fallback: float) -> float:
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return fallback
        return max(lo, min(hi, f))
    except (TypeError, ValueError):
        return fallback


def _clean_int(val: Any, lo: int, hi: int, fallback: int) -> int:
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return fallback
        return max(lo, min(hi, int(round(f))))
    except (TypeError, ValueError):
        return fallback


def sanitize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    preset = raw.get("preset")
    if isinstance(preset, str) and (preset in PRESETS or preset == "custom"):
        cfg["preset"] = preset

    for key in (
        "primary_color",
        "secondary_color",
        "core_color",
        "body_color",
        "trail_color",
        "ripple_color",
        "ripple_right_color",
    ):
        cfg[key] = _clean_hex(raw.get(key), cfg[key])

    cfg["border_color"] = _clean_optional_hex(raw.get("border_color"), cfg["border_color"])
    cfg["border_color_2"] = _clean_optional_hex(raw.get("border_color_2"), cfg["border_color_2"])
    if cfg["preset"] in PRESETS:
        cfg["border_style"] = PRESETS[cfg["preset"]].get("border_style", "classic")
    elif raw.get("border_style") in VALID_BORDER_STYLES:
        cfg["border_style"] = raw["border_style"]
    cfg["inside_colors"] = _clean_hex_list(raw.get("inside_colors"), cfg["inside_colors"])

    if raw.get("pattern") in VALID_PATTERNS:
        cfg["pattern"] = raw["pattern"]
    if raw.get("outside_effect") in VALID_OUTSIDE_EFFECTS:
        cfg["outside_effect"] = raw["outside_effect"]
    # celestial_cosmos is strictly exclusive to Celestial Nebula
    if cfg["outside_effect"] == "celestial_cosmos" and cfg["preset"] != "celestial_nebula":
        cfg["outside_effect"] = "none"
    try:
        cs = int(raw.get("cursor_size", cfg["cursor_size"]))
        cfg["cursor_size"] = max(24, min(192, cs))
    except (TypeError, ValueError):
        pass
    raw_addons = raw.get("addons")
    if is_standalone_shape_cfg(cfg):
        cfg["addons"] = []
    elif isinstance(raw_addons, list):
        clean_ad: list[str] = []
        for a in raw_addons:
            if isinstance(a, str) and a in VALID_ADDONS:
                clean_ad = [a]
                break
        cfg["addons"] = clean_ad
    if raw.get("trail_style") in VALID_TRAIL_STYLES:
        cfg["trail_style"] = raw["trail_style"]
    # Exclusive trails
    if cfg["trail_style"] == "dismantle_slash" and cfg["preset"] != "crimson_katana":
        cfg["trail_style"] = "laser"
    if cfg["trail_style"] == "prism_beam" and cfg["preset"] != "cyber_prism":
        cfg["trail_style"] = "laser"
    if cfg["trail_style"] == "hypercube_trail" and cfg["preset"] not in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
        cfg["trail_style"] = "laser"
    if cfg["trail_style"] == "event_horizon_wake" and cfg["preset"] != "black_hole":
        cfg["trail_style"] = "laser"
    if raw.get("ripple_style") in VALID_RIPPLE_STYLES:
        cfg["ripple_style"] = raw["ripple_style"]
    # Exclusive ripples
    if cfg["ripple_style"] == "cleave_impact" and cfg["preset"] != "crimson_katana":
        cfg["ripple_style"] = "subtle"
    if cfg["ripple_style"] == "prism_shatter" and cfg["preset"] != "cyber_prism":
        cfg["ripple_style"] = "subtle"
    if cfg["ripple_style"] == "tesseract_collapse" and cfg["preset"] not in ("tesseract_4d", "experimental_cube", "experimental_cube_v2", "experimental_cube_v3", "experimental_photo", "replica_cube"):
        cfg["ripple_style"] = "subtle"
    if cfg["ripple_style"] == "singularity_collapse" and cfg["preset"] != "black_hole":
        cfg["ripple_style"] = "subtle"

    cfg["trail_length"] = round(_clean_float(raw.get("trail_length"), 0.08, 0.55, cfg["trail_length"]), 2)
    cfg["trail_opacity"] = round(_clean_float(raw.get("trail_opacity"), 0.15, 1.0, cfg["trail_opacity"]), 2)
    cfg["ripple_size"] = _clean_int(raw.get("ripple_size"), 12, 56, cfg["ripple_size"])
    cfg["ripple_duration"] = round(_clean_float(raw.get("ripple_duration"), 0.14, 0.60, cfg["ripple_duration"]), 2)
    cfg["ripple_opacity"] = round(_clean_float(raw.get("ripple_opacity"), 0.20, 1.0, cfg["ripple_opacity"]), 2)
    cfg["sound_enabled"] = bool(raw.get("sound_enabled", cfg["sound_enabled"]))
    cfg["bgm_enabled"] = bool(raw.get("bgm_enabled", cfg["bgm_enabled"]))
    cfg["bgm_volume"] = round(_clean_float(raw.get("bgm_volume"), 0.05, 1.0, cfg["bgm_volume"]), 2)
    cfg["auto_apply_cursor"] = bool(raw.get("auto_apply_cursor", cfg["auto_apply_cursor"]))
    return cfg


def load_config() -> dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        return dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sanitize_config(data)
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = sanitize_config(raw)
    tmp_path = f"{CONFIG_PATH}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp_path, CONFIG_PATH)
    return cfg


def load_user_default() -> dict[str, Any]:
    if not os.path.exists(USER_DEFAULT_PATH):
        return dict(DEFAULT_CONFIG)
    try:
        with open(USER_DEFAULT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sanitize_config(data)
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_user_default(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = sanitize_config(raw)
    tmp_path = f"{USER_DEFAULT_PATH}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp_path, USER_DEFAULT_PATH)
    return cfg


def hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    h = _clean_hex(hex_color, "#00ebff").lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
