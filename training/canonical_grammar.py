"""
Canonical Manipulation Language & Zero-Parameter Token Vocabulary.

Bridges high-level task planners (VLMs) with high-frequency Diffusion Transformers (DiT)
by representing manipulation as topological and physical state transitions rather than
raw continuous geometry.

Clause Structure:
    [STEP] ARM(Verb, Anchor) | MODE(Compliance) | HAND(Action, Target) -> GUARD(Condition)
"""

import re
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union
from enum import Enum


# -----------------------------------------------------------------------------
# 1. The Canonical Vocabulary (Zero-Parameter Tokens)
# -----------------------------------------------------------------------------

class SpatialAnchor(str, Enum):
    OBJ_BODY = "OBJ_BODY"
    OBJ_END = "OBJ_END"
    OBJ_AXIS = "OBJ_AXIS"
    ENV_SURFACE = "ENV_SURFACE"
    ENV_EDGE = "ENV_EDGE"
    GOAL_ZONE = "GOAL_ZONE"
    IN_HAND = "IN_HAND"


class ArmMacroVerb(str, Enum):
    APPROACH = "APPROACH"
    ALIGN_PARALLEL = "ALIGN_PARALLEL"
    ALIGN_OBLIQUE = "ALIGN_OBLIQUE"
    ALIGN_NORMAL = "ALIGN_NORMAL"
    DESCEND = "DESCEND"
    RETRACT = "RETRACT"
    SLIDE = "SLIDE"
    PIVOT = "PIVOT"
    TRANSPORT = "TRANSPORT"


class ComplianceModifier(str, Enum):
    RIGID = "RIGID"
    SOFT_NORMAL = "SOFT_NORMAL"
    SOFT_ISO = "SOFT_ISO"
    ACTIVE_PRESS = "ACTIVE_PRESS"


class HandTopology(str, Enum):
    # Pre-shapes
    OPEN_SPREAD = "OPEN_SPREAD"
    PRESHAPE_PINCH_BI = "PRESHAPE_PINCH_BI"
    PRESHAPE_PINCH_TRI = "PRESHAPE_PINCH_TRI"
    PRESHAPE_WRAP = "PRESHAPE_WRAP"
    PRESHAPE_HOOK = "PRESHAPE_HOOK"
    INDEX_EXTEND = "INDEX_EXTEND"
    # Contact Actions
    WEDGE_SWEEP = "WEDGE_SWEEP"
    OPPOSE_CLOSE = "OPPOSE_CLOSE"
    CANTILEVER_TIP = "CANTILEVER_TIP"
    SQUEEZE_LOCK = "SQUEEZE_LOCK"
    FINGER_GAIT = "FINGER_GAIT"
    FINGER_ROLL = "FINGER_ROLL"
    RELEASE = "RELEASE"


class SensoryGuard(str, Enum):
    UNTIL_PROXIMITY = "UNTIL_PROXIMITY"
    UNTIL_ENV_CONTACT = "UNTIL_ENV_CONTACT"
    UNTIL_OBJ_CONTACT = "UNTIL_OBJ_CONTACT"
    UNTIL_FORCE_CLOSURE = "UNTIL_FORCE_CLOSURE"
    UNTIL_SEPARATED = "UNTIL_SEPARATED"
    UNTIL_ALIGNED = "UNTIL_ALIGNED"


# Build explicit mapping from token string to unique discrete integer ID
VOCABULARY_MAPS = {
    "anchor": {token.value: idx for idx, token in enumerate(SpatialAnchor)},
    "arm_verb": {token.value: idx for idx, token in enumerate(ArmMacroVerb)},
    "compliance": {token.value: idx for idx, token in enumerate(ComplianceModifier)},
    "hand": {token.value: idx for idx, token in enumerate(HandTopology)},
    "guard": {token.value: idx for idx, token in enumerate(SensoryGuard)},
}

VOCAB_SIZES = {k: len(v) for k, v in VOCABULARY_MAPS.items()}


# -----------------------------------------------------------------------------
# 2. Canonical Clause Representation & Parser
# -----------------------------------------------------------------------------

class CanonicalClause:
    """Represents a single executable manipulation clause."""

    def __init__(self,
                 step: str,
                 arm_verb: ArmMacroVerb,
                 arm_anchor: SpatialAnchor,
                 compliance: ComplianceModifier,
                 hand_action: HandTopology,
                 hand_target: SpatialAnchor,
                 guard: SensoryGuard):
        self.step = step
        self.arm_verb = arm_verb
        self.arm_anchor = arm_anchor
        self.compliance = compliance
        self.hand_action = hand_action
        self.hand_target = hand_target
        self.guard = guard

    def to_token_ids(self) -> Dict[str, int]:
        """Converts semantic clause to discrete token IDs."""
        return {
            "arm_verb": VOCABULARY_MAPS["arm_verb"][self.arm_verb.value],
            "arm_anchor": VOCABULARY_MAPS["anchor"][self.arm_anchor.value],
            "compliance": VOCABULARY_MAPS["compliance"][self.compliance.value],
            "hand_action": VOCABULARY_MAPS["hand"][self.hand_action.value],
            "hand_target": VOCABULARY_MAPS["anchor"][self.hand_target.value],
            "guard": VOCABULARY_MAPS["guard"][self.guard.value],
        }

    def __repr__(self) -> str:
        return (f"[{self.step}] ARM({self.arm_verb.value}, {self.arm_anchor.value}) | "
                f"MODE({self.compliance.value}) | "
                f"HAND({self.hand_action.value}, {self.hand_target.value}) -> "
                f"GUARD({self.guard.value})")


class CanonicalGrammarParser:
    """Parses text instructions into structured CanonicalClause objects."""

    PATTERN = re.compile(
        r"\[(?P<step>\w+)\]\s*"
        r"ARM\((?P<arm_verb>\w+),\s*(?P<arm_anchor>\w+)\)\s*\|\s*"
        r"MODE\((?P<compliance>\w+)\)\s*\|\s*"
        r"HAND\((?P<hand_action>\w+),\s*(?P<hand_target>\w+)\)\s*->\s*"
        r"GUARD\((?P<guard>\w+)\)"
    )

    @classmethod
    def parse_line(cls, line: str) -> Optional[CanonicalClause]:
        line = line.strip()
        if not line or line.startswith("#"):
            return None
        match = cls.PATTERN.search(line)
        if not match:
            raise ValueError(f"Clause does not match canonical grammar: '{line}'")
        groups = match.groupdict()
        return CanonicalClause(
            step=groups["step"],
            arm_verb=ArmMacroVerb(groups["arm_verb"]),
            arm_anchor=SpatialAnchor(groups["arm_anchor"]),
            compliance=ComplianceModifier(groups["compliance"]),
            hand_action=HandTopology(groups["hand_action"]),
            hand_target=SpatialAnchor(groups["hand_target"]),
            guard=SensoryGuard(groups["guard"])
        )

    @classmethod
    def parse_program(cls, program_text: str) -> List[CanonicalClause]:
        clauses = []
        for line in program_text.strip().splitlines():
            c = cls.parse_line(line)
            if c is not None:
                clauses.append(c)
        return clauses


# -----------------------------------------------------------------------------
# 3. DiT / Policy Condition Vector Projector
# -----------------------------------------------------------------------------

class CanonicalConditioningEmbedding(nn.Module):
    """
    Embeds discrete canonical tokens and projects them to a fixed-dimensional conditioning
    vector c_cmd for Diffusion Transformer (DiT) cross-attention / AdaLN-Zero.
    """

    def __init__(self,
                 embed_dim: int = 64,
                 output_dim: int = 512):
        super().__init__()
        self.arm_verb_emb = nn.Embedding(VOCAB_SIZES["arm_verb"], embed_dim)
        self.arm_anchor_emb = nn.Embedding(VOCAB_SIZES["anchor"], embed_dim)
        self.compliance_emb = nn.Embedding(VOCAB_SIZES["compliance"], embed_dim)
        self.hand_action_emb = nn.Embedding(VOCAB_SIZES["hand"], embed_dim)
        self.hand_target_emb = nn.Embedding(VOCAB_SIZES["anchor"], embed_dim)
        self.guard_emb = nn.Embedding(VOCAB_SIZES["guard"], embed_dim)

        total_input_dim = embed_dim * 6
        self.mlp = nn.Sequential(
            nn.Linear(total_input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, token_ids: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        token_ids: dictionary of 1D tensors (batch_size,)
        Returns: [batch_size, output_dim] continuous conditioning vector c_cmd
        """
        e_arm = self.arm_verb_emb(token_ids["arm_verb"])
        e_anchor = self.arm_anchor_emb(token_ids["arm_anchor"])
        e_comp = self.compliance_emb(token_ids["compliance"])
        e_hand = self.hand_action_emb(token_ids["hand_action"])
        e_htarget = self.hand_target_emb(token_ids["hand_target"])
        e_guard = self.guard_emb(token_ids["guard"])

        cat_emb = torch.cat([e_arm, e_anchor, e_comp, e_hand, e_htarget, e_guard], dim=-1)
        c_cmd = self.mlp(cat_emb)
        return c_cmd
