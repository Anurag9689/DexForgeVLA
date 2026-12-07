"""
Pure-Python USDCraft v2 -> MuJoCo MJCF + <flexcomp> Asset Importer Package.

Converts NVIDIA USDCraft / USDCraft-Daily-10K OpenUSD stages (`.usdc`/`.usd`/`.urdf`)
into simulation-ready MuJoCo models (`rigid`, `articulated`, `flex_soft`, `flex_cloth`,
`flex_rod`), enforces Shadow Hand graspability limits, and validates 200-step drop stability
without requiring NVIDIA Isaac Sim or Omniverse.
"""

from assets.usdcraft_importer.graspability_gate import GraspabilityReport, evaluate_graspability
from assets.usdcraft_importer.hf_fetcher import download_selected_assets, fetch_usdcraft_candidates
from assets.usdcraft_importer.mjcf_builder import (
    CatalogEntry,
    build_mjcf_asset,
    load_usdcraft_catalog,
    save_usdcraft_catalog,
)
from assets.usdcraft_importer.usd_parser import (
    ParsedAssetIR,
    ParsedJoint,
    ParsedLink,
    ParsedMaterial,
    ParsedMeshPart,
    parse_asset,
)
from assets.usdcraft_importer.validator import ValidationResult, convert_usd_or_urdf_to_mjcf, validate_mjcf_asset

__all__ = [
    "ParsedMaterial",
    "ParsedMeshPart",
    "ParsedJoint",
    "ParsedLink",
    "ParsedAssetIR",
    "GraspabilityReport",
    "CatalogEntry",
    "ValidationResult",
    "fetch_usdcraft_candidates",
    "download_selected_assets",
    "parse_asset",
    "evaluate_graspability",
    "build_mjcf_asset",
    "validate_mjcf_asset",
    "convert_usd_or_urdf_to_mjcf",
    "load_usdcraft_catalog",
    "save_usdcraft_catalog",
]
