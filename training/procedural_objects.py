"""
Procedural Multi-Object Generator for DexGraspVLA & DiT Training.

Generates a wide variety of basic geometric primitives and derived composite objects
with randomized dimensions (from pinchable 1-3cm items to power-graspable 7-10cm objects),
physical attributes (mass, friction, restitution), and visual appearances.
"""

import random
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


# Palette of high-contrast distinct colors with human-readable semantic names
COLOR_PALETTE = {
    "red": [0.85, 0.15, 0.15, 1.0],
    "crimson": [0.70, 0.05, 0.10, 1.0],
    "green": [0.15, 0.75, 0.20, 1.0],
    "forest_green": [0.10, 0.45, 0.15, 1.0],
    "blue": [0.15, 0.35, 0.85, 1.0],
    "cyan": [0.10, 0.75, 0.85, 1.0],
    "yellow": [0.95, 0.85, 0.10, 1.0],
    "orange": [0.95, 0.50, 0.10, 1.0],
    "purple": [0.60, 0.15, 0.75, 1.0],
    "pink": [0.90, 0.35, 0.65, 1.0],
    "white": [0.90, 0.90, 0.90, 1.0],
    "gray": [0.50, 0.50, 0.50, 1.0],
    "dark_slate": [0.20, 0.22, 0.25, 1.0],
    "gold": [0.85, 0.70, 0.20, 1.0],
}


@dataclass
class GeneratedObject:
    name: str
    category: str  # 'primitive' or 'composite'
    shape_type: str  # 'box', 'cylinder', 'sphere', 'mug', 'bottle', etc.
    color_name: str
    rgba: List[float]
    mass: float
    friction: Tuple[float, float, float]
    bounding_box: Tuple[float, float, float]  # (dx, dy, dz) half-sizes
    grasp_anchors: Dict[str, List[float]]  # Anchor offsets: 'OBJ_BODY', 'OBJ_END', 'OBJ_AXIS'
    xml_string: str


class ProceduralObjectGenerator:
    """Generates procedural objects with realistic physical and visual variety for policy training."""

    def __init__(self, rng_seed: Optional[int] = None, wide_physics: bool = False):
        self.wide_physics = bool(wide_physics)
        if rng_seed is not None:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

    def sample_color(self) -> Tuple[str, List[float]]:
        color_name = random.choice(list(COLOR_PALETTE.keys()))
        rgba = list(COLOR_PALETTE[color_name])
        # Add subtle jitter to RGB channels for visual diversity
        rgba[0] = float(np.clip(rgba[0] + random.uniform(-0.04, 0.04), 0.0, 1.0))
        rgba[1] = float(np.clip(rgba[1] + random.uniform(-0.04, 0.04), 0.0, 1.0))
        rgba[2] = float(np.clip(rgba[2] + random.uniform(-0.04, 0.04), 0.0, 1.0))
        return color_name, rgba

    def sample_physics(self, volume: float) -> Tuple[float, Tuple[float, float, float]]:
        if self.wide_physics:
            # Explicit coverage of slippery (0.25-0.50), medium, and grippy regimes + light-to-heavy masses
            u_m = random.random()
            if u_m < 0.25:
                mass = round(random.uniform(0.25, 0.45), 3)
            else:
                density = random.uniform(250.0, 1400.0)
                mass = max(0.03, min(0.45, round(volume * density, 3)))
            u_f = random.random()
            if u_f < 0.30:
                slide_fric = round(random.uniform(0.25, 0.50), 2)
            elif u_f < 0.75:
                slide_fric = round(random.uniform(0.55, 1.05), 2)
            else:
                slide_fric = round(random.uniform(1.05, 1.40), 2)
        else:
            # Density range: ~200 kg/m^3 (lightweight foam/plastic) to ~1500 kg/m^3 (dense plastic/hardwood)
            density = random.uniform(250.0, 1200.0)
            mass = max(0.02, min(0.35, round(volume * density, 3)))
            slide_fric = round(random.uniform(0.6, 1.4), 2)

        torsion_fric = round(random.uniform(0.002, 0.006), 4)
        roll_fric = round(random.uniform(0.0001, 0.0005), 4)
        return mass, (slide_fric, torsion_fric, roll_fric)

    # -------------------------------------------------------------
    # Primitive Generators
    # -------------------------------------------------------------

    def generate_box(self, name: str, size_scale: str = "medium") -> GeneratedObject:
        """
        size_scale: 'small' (pinchable block), 'medium' (carton/box), 'flat' (phone/domino)
        """
        color_name, rgba = self.sample_color()
        if size_scale == "small":
            hx = random.uniform(0.010, 0.018)
            hy = random.uniform(0.010, 0.018)
            hz = random.uniform(0.010, 0.020)
        elif size_scale == "flat":
            hx = random.uniform(0.025, 0.045)
            hy = random.uniform(0.015, 0.030)
            hz = random.uniform(0.005, 0.012)
        else:  # medium
            hx = random.uniform(0.020, 0.035)
            hy = random.uniform(0.020, 0.035)
            hz = random.uniform(0.035, 0.065)

        vol = (2 * hx) * (2 * hy) * (2 * hz)
        mass, friction = self.sample_physics(vol)

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <geom name="{name}_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" 
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <site name="{name}_body" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_top" pos="0 0 {hz:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="primitive",
            shape_type=f"box_{size_scale}",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(hx, hy, hz),
            grasp_anchors={"OBJ_BODY": [0, 0, 0], "OBJ_END": [0, 0, hz], "OBJ_AXIS": [0, 0, 1]},
            xml_string=xml
        )

    def generate_cylinder(self, name: str, size_scale: str = "medium") -> GeneratedObject:
        """
        size_scale: 'slender' (pen/marker), 'can' (soda/jar), 'disk' (puck/lid)
        """
        color_name, rgba = self.sample_color()
        if size_scale == "slender":
            r = random.uniform(0.006, 0.010)
            hz = random.uniform(0.050, 0.075)
        elif size_scale == "disk":
            r = random.uniform(0.030, 0.045)
            hz = random.uniform(0.008, 0.015)
        else:  # can
            r = random.uniform(0.022, 0.035)
            hz = random.uniform(0.040, 0.065)

        vol = math.pi * (r ** 2) * (2 * hz)
        mass, friction = self.sample_physics(vol)

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <geom name="{name}_geom" type="cylinder" size="{r:.4f} {hz:.4f}" 
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <site name="{name}_body" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_top" pos="0 0 {hz:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="primitive",
            shape_type=f"cylinder_{size_scale}",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(r, r, hz),
            grasp_anchors={"OBJ_BODY": [0, 0, 0], "OBJ_END": [0, 0, hz], "OBJ_AXIS": [0, 0, 1]},
            xml_string=xml
        )

    def generate_pen(self, name: str) -> GeneratedObject:
        """Ultra-slender lying pen/stylus resting flat horizontally along local X on the tabletop."""
        color_name, rgba = self.sample_color()
        r = random.uniform(0.0045, 0.0065)
        hz = random.uniform(0.060, 0.075)
        vol = math.pi * (r ** 2) * (2.0 * hz)
        if self.wide_physics:
            mass = round(random.uniform(0.015, 0.035), 3)
            slide_fric = round(random.uniform(0.75, 1.15), 2)
        else:
            mass = max(0.015, min(0.035, round(vol * 1400.0, 3)))
            slide_fric = round(random.uniform(0.80, 1.15), 2)
        friction = (slide_fric, 0.004, 0.0003)

        # Rotate cylinder geom 90 deg around Y so the pen spawns lying horizontally along X
        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.002"/>
            <geom name="{name}_geom" type="cylinder" size="{r:.4f} {hz:.4f}"
                  quat="0.7071 0 0.7071 0"
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}"
                  mass="{mass:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <site name="{name}_body" pos="0 0 0" size="0.0025" group="4"/>
            <site name="{name}_end" pos="{hz:.4f} 0 0" size="0.0025" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="primitive",
            shape_type="pen",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(hz, r, r),
            grasp_anchors={"OBJ_BODY": [0, 0, 0], "OBJ_END": [hz, 0, 0], "OBJ_AXIS": [1, 0, 0]},
            xml_string=xml,
        )

    def generate_sphere(self, name: str, size_scale: str = "medium") -> GeneratedObject:
        """
        size_scale: 'small' (marble/ping-pong), 'medium' (tennis/lemon), 'large' (apple/orange)
        """
        color_name, rgba = self.sample_color()
        if size_scale == "small":
            r = random.uniform(0.012, 0.018)
        elif size_scale == "large":
            r = random.uniform(0.036, 0.045)
        else:  # medium
            r = random.uniform(0.024, 0.033)

        vol = (4.0 / 3.0) * math.pi * (r ** 3)
        mass, friction = self.sample_physics(vol)

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <geom name="{name}_geom" type="sphere" size="{r:.4f}" 
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <site name="{name}_body" pos="0 0 0" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="primitive",
            shape_type=f"sphere_{size_scale}",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(r, r, r),
            grasp_anchors={"OBJ_BODY": [0, 0, 0], "OBJ_END": [0, 0, r], "OBJ_AXIS": [0, 0, 1]},
            xml_string=xml
        )

    def generate_capsule(self, name: str) -> GeneratedObject:
        """Capsule/Pill shape."""
        color_name, rgba = self.sample_color()
        r = random.uniform(0.012, 0.022)
        hz = random.uniform(0.025, 0.050)
        vol = (math.pi * (r ** 2) * (2 * hz)) + ((4.0 / 3.0) * math.pi * (r ** 3))
        mass, friction = self.sample_physics(vol)

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <geom name="{name}_geom" type="capsule" size="{r:.4f} {hz:.4f}" 
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <site name="{name}_body" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_top" pos="0 0 {hz + r:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="primitive",
            shape_type="capsule",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(r, r, hz + r),
            grasp_anchors={"OBJ_BODY": [0, 0, 0], "OBJ_END": [0, 0, hz + r], "OBJ_AXIS": [0, 0, 1]},
            xml_string=xml
        )

    # -------------------------------------------------------------
    # Composite / Derived Object Generators
    # -------------------------------------------------------------

    def generate_mug(self, name: str) -> GeneratedObject:
        """Mug: Cylindrical vessel with attached curved side handle."""
        color_name, rgba = self.sample_color()
        body_r = random.uniform(0.028, 0.038)
        body_hz = random.uniform(0.038, 0.052)
        handle_r = random.uniform(0.004, 0.006)
        handle_out = body_r + 0.015

        vol = (math.pi * (body_r ** 2) * (2 * body_hz)) * 1.25
        mass, friction = self.sample_physics(vol)

        # Handle built from composite capsule geoms
        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <!-- Mug Body -->
            <geom name="{name}_body" type="cylinder" size="{body_r:.4f} {body_hz:.4f}" 
                  rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.8:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <!-- Mug Handle -->
            <geom name="{name}_handle_top" type="capsule" fromto="{body_r * 0.8:.4f} 0 {body_hz * 0.6:.4f} {handle_out:.4f} 0 {body_hz * 0.6:.4f}" 
                  size="{handle_r:.4f}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.06:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <geom name="{name}_handle_mid" type="capsule" fromto="{handle_out:.4f} 0 {body_hz * 0.6:.4f} {handle_out:.4f} 0 {-body_hz * 0.6:.4f}" 
                  size="{handle_r:.4f}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.08:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <geom name="{name}_handle_bot" type="capsule" fromto="{handle_out:.4f} 0 {-body_hz * 0.6:.4f} {body_r * 0.8:.4f} 0 {-body_hz * 0.6:.4f}" 
                  size="{handle_r:.4f}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.06:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <site name="{name}_body_anchor" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_handle_anchor" pos="{handle_out:.4f} 0 0" size="0.003" group="4"/>
            <site name="{name}_rim" pos="0 0 {body_hz:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="composite",
            shape_type="mug",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(handle_out + handle_r, body_r, body_hz),
            grasp_anchors={
                "OBJ_BODY": [0, 0, 0],
                "OBJ_HANDLE": [handle_out, 0, 0],
                "OBJ_END": [0, 0, body_hz],
                "OBJ_AXIS": [0, 0, 1]
            },
            xml_string=xml
        )

    def generate_bottle(self, name: str) -> GeneratedObject:
        """Bottle: Body cylinder + narrow neck cylinder + cap."""
        color_name, rgba = self.sample_color()
        cap_color_name, cap_rgba = self.sample_color()

        body_r = random.uniform(0.024, 0.034)
        body_hz = random.uniform(0.035, 0.050)
        neck_r = random.uniform(0.010, 0.014)
        neck_hz = random.uniform(0.015, 0.025)
        cap_r = neck_r + 0.002
        cap_hz = 0.006

        vol = (math.pi * body_r**2 * 2*body_hz) + (math.pi * neck_r**2 * 2*neck_hz)
        mass, friction = self.sample_physics(vol)

        neck_z = body_hz + neck_hz
        cap_z = body_hz + 2 * neck_hz + cap_hz
        total_hz = body_hz + 2 * neck_hz + 2 * cap_hz

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <!-- Main Body -->
            <geom name="{name}_body" type="cylinder" size="{body_r:.4f} {body_hz:.4f}" 
                  pos="0 0 0" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.75:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <!-- Narrow Neck -->
            <geom name="{name}_neck" type="cylinder" size="{neck_r:.4f} {neck_hz:.4f}" 
                  pos="0 0 {neck_z:.4f}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.18:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <!-- Cap -->
            <geom name="{name}_cap" type="cylinder" size="{cap_r:.4f} {cap_hz:.4f}" 
                  pos="0 0 {cap_z:.4f}" rgba="{cap_rgba[0]:.3f} {cap_rgba[1]:.3f} {cap_rgba[2]:.3f} {cap_rgba[3]:.1f}" 
                  mass="{mass * 0.07:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <site name="{name}_body_anchor" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_neck_anchor" pos="0 0 {neck_z:.4f}" size="0.003" group="4"/>
            <site name="{name}_cap_anchor" pos="0 0 {cap_z:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="composite",
            shape_type="bottle",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(body_r, body_r, total_hz),
            grasp_anchors={
                "OBJ_BODY": [0, 0, 0],
                "OBJ_NECK": [0, 0, neck_z],
                "OBJ_END": [0, 0, cap_z],
                "OBJ_AXIS": [0, 0, 1]
            },
            xml_string=xml
        )

    def generate_dumbbell(self, name: str) -> GeneratedObject:
        """Dumbbell: Slender central cylindrical bar + two enlarged spherical/cylindrical end masses."""
        color_name, rgba = self.sample_color()
        bar_r = random.uniform(0.008, 0.012)
        bar_hx = random.uniform(0.035, 0.055)
        end_r = random.uniform(0.022, 0.032)

        vol = (math.pi * bar_r**2 * 2*bar_hx) + 2 * ((4.0 / 3.0) * math.pi * end_r**3)
        mass, friction = self.sample_physics(vol)

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <!-- Central Handle Bar -->
            <geom name="{name}_bar" type="cylinder" size="{bar_r:.4f} {bar_hx:.4f}" 
                  pos="0 0 0" quat="0.707 0 0.707 0" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.3:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <!-- Left End Mass -->
            <geom name="{name}_end_left" type="sphere" size="{end_r:.4f}" 
                  pos="{-bar_hx - end_r * 0.6:.4f} 0 0" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.35:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <!-- Right End Mass -->
            <geom name="{name}_end_right" type="sphere" size="{end_r:.4f}" 
                  pos="{bar_hx + end_r * 0.6:.4f} 0 0" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.35:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <site name="{name}_body_anchor" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_left_end" pos="{-bar_hx - end_r:.4f} 0 0" size="0.003" group="4"/>
            <site name="{name}_right_end" pos="{bar_hx + end_r:.4f} 0 0" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="composite",
            shape_type="dumbbell",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(bar_hx + end_r, end_r, end_r),
            grasp_anchors={
                "OBJ_BODY": [0, 0, 0],
                "OBJ_END": [bar_hx + end_r, 0, 0],
                "OBJ_AXIS": [1, 0, 0]
            },
            xml_string=xml
        )

    def generate_tool_tshape(self, name: str) -> GeneratedObject:
        """T-Tool / Hammer: Long cylindrical shaft handle with perpendicular rectangular head."""
        color_name, rgba = self.sample_color()
        head_color_name, head_rgba = self.sample_color()

        shaft_r = random.uniform(0.007, 0.011)
        shaft_hz = random.uniform(0.045, 0.070)
        head_hx = random.uniform(0.025, 0.040)
        head_hy = random.uniform(0.012, 0.018)
        head_hz = random.uniform(0.012, 0.018)

        vol = (math.pi * shaft_r**2 * 2*shaft_hz) + (2*head_hx * 2*head_hy * 2*head_hz)
        mass, friction = self.sample_physics(vol)
        head_z = shaft_hz + head_hz

        xml = f"""
        <body name="{name}" pos="0 0 0">
            <joint type="free" damping="0.001"/>
            <!-- Shaft Handle -->
            <geom name="{name}_shaft" type="cylinder" size="{shaft_r:.4f} {shaft_hz:.4f}" 
                  pos="0 0 0" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.1f}" 
                  mass="{mass * 0.4:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"
                  condim="4" solimp="0.9 0.95 0.001" solref="0.01 1"/>
            <!-- Perpendicular Head -->
            <geom name="{name}_head" type="box" size="{head_hx:.4f} {head_hy:.4f} {head_hz:.4f}" 
                  pos="0 0 {head_z:.4f}" rgba="{head_rgba[0]:.3f} {head_rgba[1]:.3f} {head_rgba[2]:.3f} {head_rgba[3]:.1f}" 
                  mass="{mass * 0.6:.3f}" friction="{friction[0]} {friction[1]} {friction[2]}"/>
            <site name="{name}_body_anchor" pos="0 0 0" size="0.003" group="4"/>
            <site name="{name}_head_anchor" pos="0 0 {head_z:.4f}" size="0.003" group="4"/>
        </body>"""

        return GeneratedObject(
            name=name,
            category="composite",
            shape_type="t_tool",
            color_name=color_name,
            rgba=rgba,
            mass=mass,
            friction=friction,
            bounding_box=(head_hx, head_hy, shaft_hz + head_hz * 2),
            grasp_anchors={
                "OBJ_BODY": [0, 0, 0],
                "OBJ_END": [0, 0, head_z],
                "OBJ_AXIS": [0, 0, 1]
            },
            xml_string=xml
        )

    # -------------------------------------------------------------
    # High-level Dataset Generator
    # -------------------------------------------------------------

    def sample_random_object(self, name: str) -> GeneratedObject:
        """Randomly samples any primitive or composite object type across the full spectrum."""
        generator_fns = [
            lambda: self.generate_box(name, size_scale="small"),
            lambda: self.generate_box(name, size_scale="medium"),
            lambda: self.generate_box(name, size_scale="flat"),
            lambda: self.generate_cylinder(name, size_scale="slender"),
            lambda: self.generate_cylinder(name, size_scale="can"),
            lambda: self.generate_cylinder(name, size_scale="disk"),
            lambda: self.generate_sphere(name, size_scale="small"),
            lambda: self.generate_sphere(name, size_scale="medium"),
            lambda: self.generate_sphere(name, size_scale="large"),
            lambda: self.generate_capsule(name),
            lambda: self.generate_mug(name),
            lambda: self.generate_bottle(name),
            lambda: self.generate_dumbbell(name),
            lambda: self.generate_tool_tshape(name),
        ]
        chosen_fn = random.choice(generator_fns)
        return chosen_fn()
