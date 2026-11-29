"""Block-state normalization, legacy 1.12 migration, and derived semantic views.

Unknown or modded legacy IDs remain explicit as ``legacy:<id>:<data>`` (never
coerced into stone/wall). Unknown modern names map to ``SemanticRole.UNKNOWN``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .schema import (
    CanonicalStructure,
    MaterialGroup,
    Orientation,
    SemanticRole,
    SemanticView,
)

COLORS_16 = (
    "white",
    "orange",
    "magenta",
    "light_blue",
    "yellow",
    "lime",
    "pink",
    "gray",
    "light_gray",
    "cyan",
    "purple",
    "blue",
    "brown",
    "green",
    "red",
    "black",
)

WOOD_6 = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak")

STONE_VARIANTS = (
    "stone",
    "granite",
    "polished_granite",
    "diorite",
    "polished_diorite",
    "andesite",
    "polished_andesite",
)

STONE_SLAB_TYPES = (
    "smooth_stone",
    "sandstone",
    "petrified_oak",
    "cobblestone",
    "brick",
    "stone_brick",
    "nether_brick",
    "quartz",
)

STAIR_IDS: Dict[int, str] = {
    53: "oak_stairs",
    67: "cobblestone_stairs",
    108: "brick_stairs",
    109: "stone_brick_stairs",
    114: "nether_brick_stairs",
    128: "sandstone_stairs",
    134: "spruce_stairs",
    135: "birch_stairs",
    136: "jungle_stairs",
    156: "quartz_stairs",
    163: "acacia_stairs",
    164: "dark_oak_stairs",
    180: "red_sandstone_stairs",
    203: "purpur_stairs",
}

DOOR_IDS: Dict[int, str] = {
    64: "oak_door",
    71: "iron_door",
    193: "spruce_door",
    194: "birch_door",
    195: "jungle_door",
    196: "acacia_door",
    197: "dark_oak_door",
}

FENCE_GATE_IDS: Dict[int, str] = {
    107: "oak_fence_gate",
    183: "spruce_fence_gate",
    184: "birch_fence_gate",
    185: "jungle_fence_gate",
    186: "dark_oak_fence_gate",
    187: "acacia_fence_gate",
}

SIMPLE_LEGACY_IDS: Dict[int, str] = {
    0: "minecraft:air",
    2: "minecraft:grass_block",
    4: "minecraft:cobblestone",
    7: "minecraft:bedrock",
    8: "minecraft:water",
    9: "minecraft:water",
    10: "minecraft:lava",
    11: "minecraft:lava",
    13: "minecraft:gravel",
    14: "minecraft:gold_ore",
    15: "minecraft:iron_ore",
    16: "minecraft:coal_ore",
    19: "minecraft:sponge",
    20: "minecraft:glass",
    21: "minecraft:lapis_ore",
    22: "minecraft:lapis_block",
    25: "minecraft:note_block",
    27: "minecraft:powered_rail",
    28: "minecraft:detector_rail",
    30: "minecraft:cobweb",
    32: "minecraft:dead_bush",
    37: "minecraft:dandelion",
    39: "minecraft:brown_mushroom",
    40: "minecraft:red_mushroom",
    41: "minecraft:gold_block",
    42: "minecraft:iron_block",
    45: "minecraft:bricks",
    46: "minecraft:tnt",
    47: "minecraft:bookshelf",
    48: "minecraft:mossy_cobblestone",
    49: "minecraft:obsidian",
    51: "minecraft:fire",
    52: "minecraft:spawner",
    56: "minecraft:diamond_ore",
    57: "minecraft:diamond_block",
    58: "minecraft:crafting_table",
    60: "minecraft:farmland",
    66: "minecraft:rail",
    70: "minecraft:stone_pressure_plate",
    72: "minecraft:oak_pressure_plate",
    73: "minecraft:redstone_ore",
    74: "minecraft:redstone_ore",
    78: "minecraft:snow",
    79: "minecraft:ice",
    80: "minecraft:snow_block",
    81: "minecraft:cactus",
    82: "minecraft:clay",
    83: "minecraft:sugar_cane",
    84: "minecraft:jukebox",
    85: "minecraft:oak_fence",
    86: "minecraft:carved_pumpkin",
    87: "minecraft:netherrack",
    88: "minecraft:soul_sand",
    89: "minecraft:glowstone",
    90: "minecraft:nether_portal",
    91: "minecraft:jack_o_lantern",
    101: "minecraft:iron_bars",
    102: "minecraft:glass_pane",
    103: "minecraft:melon",
    106: "minecraft:vine",
    110: "minecraft:mycelium",
    111: "minecraft:lily_pad",
    112: "minecraft:nether_bricks",
    113: "minecraft:nether_brick_fence",
    115: "minecraft:nether_wart",
    116: "minecraft:enchanting_table",
    117: "minecraft:brewing_stand",
    118: "minecraft:cauldron",
    119: "minecraft:end_portal",
    120: "minecraft:end_portal_frame",
    121: "minecraft:end_stone",
    122: "minecraft:dragon_egg",
    123: "minecraft:redstone_lamp",
    124: "minecraft:redstone_lamp",
    129: "minecraft:emerald_ore",
    133: "minecraft:emerald_block",
    138: "minecraft:beacon",
    147: "minecraft:light_weighted_pressure_plate",
    148: "minecraft:heavy_weighted_pressure_plate",
    152: "minecraft:redstone_block",
    153: "minecraft:nether_quartz_ore",
    154: "minecraft:hopper",
    157: "minecraft:activator_rail",
    165: "minecraft:slime_block",
    166: "minecraft:barrier",
    169: "minecraft:sea_lantern",
    172: "minecraft:terracotta",
    173: "minecraft:coal_block",
    174: "minecraft:packed_ice",
    188: "minecraft:spruce_fence",
    189: "minecraft:birch_fence",
    190: "minecraft:jungle_fence",
    191: "minecraft:dark_oak_fence",
    192: "minecraft:acacia_fence",
    198: "minecraft:end_rod",
    199: "minecraft:chorus_plant",
    200: "minecraft:chorus_flower",
    201: "minecraft:purpur_block",
    202: "minecraft:purpur_pillar",
    206: "minecraft:end_stone_bricks",
    207: "minecraft:beetroots",
    208: "minecraft:dirt_path",
    209: "minecraft:end_gateway",
    210: "minecraft:repeating_command_block",
    211: "minecraft:chain_command_block",
    212: "minecraft:frosted_ice",
    213: "minecraft:magma_block",
    214: "minecraft:nether_wart_block",
    215: "minecraft:red_nether_bricks",
    216: "minecraft:bone_block",
    217: "minecraft:structure_void",
    255: "minecraft:structure_block",
    23: "minecraft:dispenser",
    29: "minecraft:sticky_piston",
    33: "minecraft:piston",
    34: "minecraft:piston_head",
    36: "minecraft:moving_piston",
    55: "minecraft:redstone_wire",
    59: "minecraft:wheat",
    63: "minecraft:oak_sign",
    69: "minecraft:lever",
    92: "minecraft:cake",
    99: "minecraft:brown_mushroom_block",
    100: "minecraft:red_mushroom_block",
    104: "minecraft:pumpkin_stem",
    105: "minecraft:melon_stem",
    127: "minecraft:cocoa",
    131: "minecraft:tripwire_hook",
    132: "minecraft:tripwire",
    137: "minecraft:command_block",
    140: "minecraft:flower_pot",
    141: "minecraft:carrots",
    142: "minecraft:potatoes",
    144: "minecraft:skeleton_skull",
    145: "minecraft:anvil",
    151: "minecraft:daylight_detector",
    158: "minecraft:dropper",
    170: "minecraft:hay_block",
    176: "minecraft:white_banner",
    178: "minecraft:daylight_detector",
}

FACING_CARDINAL_2345 = {2: "north", 3: "south", 4: "west", 5: "east"}
STAIR_FACING = {0: "east", 1: "west", 2: "south", 3: "north"}
DOOR_FACING = {0: "east", 1: "south", 2: "west", 3: "north"}
LOG_AXIS = {0: "y", 1: "x", 2: "z", 3: "y"}

GLAZED_TERRACOTTA_IDS = {
    235 + i: f"minecraft:{color}_glazed_terracotta" for i, color in enumerate(COLORS_16)
}


def format_block_state(name: str, props: Dict[str, str] | None = None) -> str:
    """Format a canonical block state string with sorted property keys."""
    if not name.startswith(("legacy:", "unknown:")) and ":" not in name:
        name = f"minecraft:{name}"
    if not props:
        return name
    prop_str = ",".join(f"{k}={props[k]}" for k in sorted(props))
    return f"{name}[{prop_str}]"


def parse_block_state(state: str) -> Tuple[str, Dict[str, str]]:
    """Split a canonical block-state string into base name and property dict."""
    state = state.strip()
    if "[" not in state:
        name = state
        if not name.startswith(("legacy:", "unknown:")) and ":" not in name:
            name = f"minecraft:{name}"
        return name, {}
    base, rest = state.split("[", 1)
    if not base.startswith(("legacy:", "unknown:")) and ":" not in base:
        base = f"minecraft:{base}"
    props: Dict[str, str] = {}
    inner = rest.rstrip("]")
    if inner:
        for item in inner.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                props[k.strip()] = v.strip()
    return base, props


def normalize_modern_block_state(state: str) -> str:
    """Normalize modern Minecraft block state naming and property order."""
    name, props = parse_block_state(state)
    if name in {"minecraft:cave_air", "minecraft:void_air"}:
        return "minecraft:air"
    return format_block_state(name, props)


_FLIP_X_CARDINAL = {"east": "west", "west": "east", "north": "north", "south": "south"}
_CW_MC = {"east": "south", "south": "west", "west": "north", "north": "east"}


def _transform_dir(direction: str, flip_x: bool, rot_k: int) -> str:
    d = _FLIP_X_CARDINAL.get(direction, direction) if flip_x else direction
    for _ in range(rot_k % 4):
        d = _CW_MC.get(d, d)
    return d


def _transform_shape(shape: str, flip_x: bool, rot_k: int) -> str:
    # Stair shapes mirror chirality (left <-> right) under reflection only
    if shape in ("inner_left", "inner_right", "outer_left", "outer_right"):
        if not flip_x:
            return shape
        return (
            shape.replace("_left", "_right")
            if shape.endswith("_left")
            else shape.replace("_right", "_left")
        )
    # Rail ascending_<dir>
    if shape.startswith("ascending_"):
        d = shape.split("_", 1)[1]
        return f"ascending_{_transform_dir(d, flip_x, rot_k)}"
    # Rail flat/curved pairs: north_south, east_west, south_east, south_west, north_west, north_east
    if "_" in shape:
        a, b = shape.split("_", 1)
        cardinals = {"north", "south", "east", "west"}
        if a in cardinals and b in cardinals:
            ta = _transform_dir(a, flip_x, rot_k)
            tb = _transform_dir(b, flip_x, rot_k)
            pair = {ta, tb}
            if pair == {"north", "south"}:
                return "north_south"
            if pair == {"east", "west"}:
                return "east_west"
            ns = "north" if "north" in pair else "south"
            ew = "east" if "east" in pair else "west"
            return f"{ns}_{ew}"
    return shape


def rotate_block_state_d4(state: str, flip_x: bool = False, rot_k: int = 0) -> str:
    """Transform block-state properties consistently with numpy flip_x + rot90(k, axes=(0, 2)).

    Handles cardinal ``facing``, axial ``axis``, door ``hinge``, stair/rail ``shape``,
    and four-way directional connections (``north``/``east``/``south``/``west``).
    """
    base, props = parse_block_state(state)
    k_mod = rot_k % 4
    if not props or (not flip_x and k_mod == 0):
        return state
    new_props = dict(props)

    if "facing" in new_props and new_props["facing"] in _FLIP_X_CARDINAL:
        new_props["facing"] = _transform_dir(new_props["facing"], flip_x, k_mod)

    if "axis" in new_props and new_props["axis"] in ("x", "z") and (k_mod % 2 == 1):
        new_props["axis"] = "z" if new_props["axis"] == "x" else "x"

    if flip_x and new_props.get("hinge") in ("left", "right"):
        new_props["hinge"] = "right" if new_props["hinge"] == "left" else "left"

    if "shape" in new_props:
        new_props["shape"] = _transform_shape(new_props["shape"], flip_x, k_mod)

    # Permute 4-way directional attachment properties (fences, walls, panes, iron_bars, redstone)
    dir_keys = ("north", "east", "south", "west")
    if any(dk in props for dk in dir_keys):
        for old_d in dir_keys:
            if old_d in props:
                new_d = _transform_dir(old_d, flip_x, k_mod)
                if new_d in props or new_d in dir_keys:
                    new_props[new_d] = props[old_d]

    return format_block_state(base, new_props)


def legacy_id_to_block_state(block_id: int, data: int = 0) -> Tuple[str, bool]:
    """Translate legacy 1.12 numeric (block_id, data) to canonical block state.

    Returns:
        (canonical_state_str, is_mapped)
    """
    data = int(data) & 0x0F
    if block_id == 0:
        return "minecraft:air", True
    if block_id in SIMPLE_LEGACY_IDS:
        return SIMPLE_LEGACY_IDS[block_id], True

    if block_id == 1:
        name = STONE_VARIANTS[data] if data < len(STONE_VARIANTS) else "stone"
        return f"minecraft:{name}", True
    if block_id == 3:
        name = {0: "dirt", 1: "coarse_dirt", 2: "podzol"}.get(data, "dirt")
        return f"minecraft:{name}", True
    if block_id == 5:
        name = f"{WOOD_6[data]}_planks" if data < 6 else "oak_planks"
        return f"minecraft:{name}", True
    if block_id == 6:
        name = f"{WOOD_6[data & 7]}_sapling" if (data & 7) < 6 else "oak_sapling"
        return f"minecraft:{name}", True
    if block_id == 12:
        return ("minecraft:red_sand" if data == 1 else "minecraft:sand"), True
    if block_id == 17:
        wood = WOOD_6[data & 3]
        axis = LOG_AXIS[(data >> 2) & 3]
        return format_block_state(f"minecraft:{wood}_log", {"axis": axis}), True
    if block_id == 162:
        wood = "acacia" if (data & 3) == 0 else "dark_oak"
        axis = LOG_AXIS[(data >> 2) & 3]
        return format_block_state(f"minecraft:{wood}_log", {"axis": axis}), True
    if block_id == 18:
        wood = WOOD_6[data & 3]
        return f"minecraft:{wood}_leaves", True
    if block_id == 161:
        wood = "acacia" if (data & 3) == 0 else "dark_oak"
        return f"minecraft:{wood}_leaves", True
    if block_id == 24:
        name = {0: "sandstone", 1: "chiseled_sandstone", 2: "cut_sandstone"}.get(
            data, "sandstone"
        )
        return f"minecraft:{name}", True
    if block_id == 26:
        facing = DOOR_FACING.get(data & 3, "north")
        part = "head" if (data & 8) else "foot"
        return format_block_state("minecraft:red_bed", {"facing": facing, "part": part}), True
    if block_id == 31:
        name = {0: "dead_bush", 1: "grass", 2: "fern"}.get(data, "grass")
        return f"minecraft:{name}", True
    if block_id == 35:
        return f"minecraft:{COLORS_16[data]}_wool", True
    if block_id == 38:
        flowers = (
            "poppy",
            "blue_orchid",
            "allium",
            "azure_bluet",
            "red_tulip",
            "orange_tulip",
            "white_tulip",
            "pink_tulip",
            "oxeye_daisy",
        )
        name = flowers[data] if data < len(flowers) else "poppy"
        return f"minecraft:{name}", True
    if block_id in (43, 44):
        idx = data & 7
        base = STONE_SLAB_TYPES[idx] if idx < len(STONE_SLAB_TYPES) else "stone"
        slab_type = "double" if block_id == 43 else ("top" if (data & 8) else "bottom")
        return format_block_state(f"minecraft:{base}_slab", {"type": slab_type}), True
    if block_id in (125, 126):
        idx = data & 7
        wood = WOOD_6[idx] if idx < 6 else "oak"
        slab_type = "double" if block_id == 125 else ("top" if (data & 8) else "bottom")
        return format_block_state(f"minecraft:{wood}_slab", {"type": slab_type}), True
    if block_id in (181, 182):
        slab_type = "double" if block_id == 181 else ("top" if (data & 8) else "bottom")
        return format_block_state("minecraft:red_sandstone_slab", {"type": slab_type}), True
    if block_id in (204, 205):
        slab_type = "double" if block_id == 204 else ("top" if (data & 8) else "bottom")
        return format_block_state("minecraft:purpur_slab", {"type": slab_type}), True
    if block_id in STAIR_IDS:
        facing = STAIR_FACING[data & 3]
        half = "top" if (data & 4) else "bottom"
        return format_block_state(f"minecraft:{STAIR_IDS[block_id]}", {"facing": facing, "half": half}), True
    if block_id in DOOR_IDS:
        half = "upper" if (data & 8) else "lower"
        props = {"half": half}
        if half == "lower":
            props["facing"] = DOOR_FACING[data & 3]
            props["open"] = "true" if (data & 4) else "false"
        else:
            props["hinge"] = "right" if (data & 1) else "left"
        return format_block_state(f"minecraft:{DOOR_IDS[block_id]}", props), True
    if block_id in FENCE_GATE_IDS:
        facing = DOOR_FACING[data & 3]
        is_open = "true" if (data & 4) else "false"
        return format_block_state(f"minecraft:{FENCE_GATE_IDS[block_id]}", {"facing": facing, "open": is_open}), True
    if block_id in (50, 75, 76):
        base = {50: "torch", 75: "redstone_torch", 76: "redstone_torch"}[block_id]
        wall_facing = {1: "east", 2: "west", 3: "south", 4: "north"}.get(data)
        if wall_facing:
            return format_block_state(f"minecraft:{base.replace('torch', 'wall_torch')}", {"facing": wall_facing}), True
        return f"minecraft:{base}", True
    if block_id in (54, 130, 146):
        base = {54: "chest", 130: "ender_chest", 146: "trapped_chest"}[block_id]
        facing = FACING_CARDINAL_2345.get(data)
        return format_block_state(f"minecraft:{base}", {"facing": facing} if facing else None), True
    if block_id in (61, 62):
        facing = FACING_CARDINAL_2345.get(data)
        return format_block_state("minecraft:furnace", {"facing": facing} if facing else None), True
    if block_id == 65:
        facing = FACING_CARDINAL_2345.get(data)
        return format_block_state("minecraft:ladder", {"facing": facing} if facing else None), True
    if block_id == 68:
        facing = FACING_CARDINAL_2345.get(data)
        return format_block_state("minecraft:oak_wall_sign", {"facing": facing} if facing else None), True
    if block_id in (77, 143):
        btn_name = "stone_button" if block_id == 77 else "oak_button"
        facing = {1: "east", 2: "west", 3: "south", 4: "north"}.get(data & 7)
        return format_block_state(f"minecraft:{btn_name}", {"facing": facing} if facing else None), True
    if block_id in (93, 94):
        facing = DOOR_FACING.get(data & 3)
        return format_block_state("minecraft:repeater", {"facing": facing} if facing else None), True
    if block_id in (96, 167):
        trap_name = "oak_trapdoor" if block_id == 96 else "iron_trapdoor"
        facing = {0: "north", 1: "south", 2: "west", 3: "east"}.get(data & 3, "north")
        half = "top" if (data & 8) else "bottom"
        is_open = "true" if (data & 4) else "false"
        return format_block_state(f"minecraft:{trap_name}", {"facing": facing, "half": half, "open": is_open}), True
    if block_id == 97:
        infested = (
            "infested_stone",
            "infested_cobblestone",
            "infested_stone_bricks",
            "infested_mossy_stone_bricks",
            "infested_cracked_stone_bricks",
            "infested_chiseled_stone_bricks",
        )
        name = infested[data] if data < len(infested) else "infested_stone"
        return f"minecraft:{name}", True
    if block_id in (149, 150):
        facing = DOOR_FACING.get(data & 3)
        return format_block_state("minecraft:comparator", {"facing": facing} if facing else None), True
    if block_id == 175:
        double_plants = ("sunflower", "lilac", "tall_grass", "large_fern", "rose_bush", "peony")
        name = double_plants[data & 7] if (data & 7) < len(double_plants) else "tall_grass"
        half = "upper" if (data & 8) else "lower"
        return format_block_state(f"minecraft:{name}", {"half": half}), True
    if block_id == 177:
        facing = FACING_CARDINAL_2345.get(data)
        return format_block_state("minecraft:white_wall_banner", {"facing": facing} if facing else None), True
    if block_id == 95:
        return f"minecraft:{COLORS_16[data]}_stained_glass", True
    if block_id == 98:
        name = {0: "stone_bricks", 1: "mossy_stone_bricks", 2: "cracked_stone_bricks", 3: "chiseled_stone_bricks"}.get(
            data, "stone_bricks"
        )
        return f"minecraft:{name}", True
    if block_id == 139:
        name = "mossy_cobblestone_wall" if data == 1 else "cobblestone_wall"
        return f"minecraft:{name}", True
    if block_id == 155:
        if data == 1:
            return "minecraft:chiseled_quartz_block", True
        if data in (2, 3, 4):
            axis = {2: "y", 3: "x", 4: "z"}[data]
            return format_block_state("minecraft:quartz_pillar", {"axis": axis}), True
        return "minecraft:quartz_block", True
    if block_id == 159:
        return f"minecraft:{COLORS_16[data]}_terracotta", True
    if block_id == 160:
        return f"minecraft:{COLORS_16[data]}_stained_glass_pane", True
    if block_id == 168:
        name = {0: "prismarine", 1: "prismarine_bricks", 2: "dark_prismarine"}.get(data, "prismarine")
        return f"minecraft:{name}", True
    if block_id == 171:
        return f"minecraft:{COLORS_16[data]}_carpet", True
    if block_id == 179:
        name = {0: "red_sandstone", 1: "chiseled_red_sandstone", 2: "cut_red_sandstone"}.get(data, "red_sandstone")
        return f"minecraft:{name}", True
    if block_id in GLAZED_TERRACOTTA_IDS:
        facing = DOOR_FACING.get(data & 3)
        return format_block_state(GLAZED_TERRACOTTA_IDS[block_id], {"facing": facing} if facing else None), True
    if block_id == 251:
        return f"minecraft:{COLORS_16[data]}_concrete", True
    if block_id == 252:
        return f"minecraft:{COLORS_16[data]}_concrete_powder", True

    return f"legacy:{block_id}:{data}", False


TERRAIN_EXACT = {
    "dirt",
    "coarse_dirt",
    "podzol",
    "rooted_dirt",
    "grass_block",
    "mycelium",
    "sand",
    "red_sand",
    "gravel",
    "clay",
    "bedrock",
    "netherrack",
    "soul_sand",
    "soul_soil",
    "end_stone",
    "dirt_path",
    "grass_path",
    "farmland",
    "snow_block",
    "ice",
    "packed_ice",
    "blue_ice",
    "frosted_ice",
    "magma_block",
    "bone_block",
    "nether_wart_block",
    "warped_wart_block",
    "crimson_nylium",
    "warped_nylium",
    "mud",
    "packed_mud",
    "moss_carpet",
    "ancient_debris",
    "seagrass",
    "tall_seagrass",
    "kelp",
    "kelp_plant",
}

FLUID_EXACT = {"water", "lava", "bubble_column"}

DECOR_EXACT = {
    "torch",
    "wall_torch",
    "redstone_torch",
    "redstone_wall_torch",
    "soul_torch",
    "soul_wall_torch",
    "lantern",
    "soul_lantern",
    "sea_lantern",
    "glowstone",
    "shroomlight",
    "sea_pickle",
    "painting",
    "item_frame",
    "glow_item_frame",
    "armor_stand",
    "flower_pot",
    "decorated_pot",
    "chest",
    "trapped_chest",
    "ender_chest",
    "barrel",
    "crafting_table",
    "furnace",
    "smoker",
    "blast_furnace",
    "enchanting_table",
    "brewing_stand",
    "cauldron",
    "hopper",
    "jukebox",
    "note_block",
    "anvil",
    "bookshelf",
    "chiseled_bookshelf",
    "bell",
    "beacon",
    "end_rod",
    "ladder",
    "vine",
    "cobweb",
    "rail",
    "powered_rail",
    "detector_rail",
    "activator_rail",
    "snow",
    "snow_layer",
    "dandelion",
    "poppy",
    "blue_orchid",
    "allium",
    "azure_bluet",
    "red_tulip",
    "orange_tulip",
    "white_tulip",
    "pink_tulip",
    "oxeye_daisy",
    "cornflower",
    "lily_of_the_valley",
    "wither_rose",
    "sunflower",
    "lilac",
    "rose_bush",
    "peony",
    "grass",
    "short_grass",
    "tall_grass",
    "large_fern",
    "fern",
    "dead_bush",
    "brown_mushroom",
    "red_mushroom",
    "brown_mushroom_block",
    "red_mushroom_block",
    "sugar_cane",
    "cactus",
    "lily_pad",
    "nether_wart",
    "chorus_plant",
    "chorus_flower",
    "lever",
    "repeater",
    "comparator",
    "piston",
    "sticky_piston",
    "piston_head",
    "moving_piston",
    "dispenser",
    "dropper",
    "observer",
    "daylight_detector",
    "redstone_wire",
    "redstone_lamp",
    "tripwire",
    "tripwire_hook",
    "command_block",
    "repeating_command_block",
    "chain_command_block",
    "structure_block",
    "cake",
    "wheat",
    "carrots",
    "potatoes",
    "beetroots",
    "pumpkin_stem",
    "melon_stem",
    "cocoa",
    "chain",
    "iron_chain",
    "scaffolding",
    "fire",
    "soul_fire",
    "campfire",
    "soul_campfire",
    "lectern",
    "cartography_table",
    "loom",
    "smithing_table",
    "stonecutter",
    "grindstone",
    "composter",
    "bee_nest",
    "beehive",
    "sponge",
    "wet_sponge",
    "tnt",
    "slime",
    "slime_block",
    "honey_block",
    "honeycomb_block",
    "lightning_rod",
    "end_crystal",
    "conduit",
    "nether_portal",
    "end_portal",
    "end_portal_frame",
    "end_gateway",
}

DECOR_SUFFIXES = (
    "_bed",
    "_carpet",
    "_banner",
    "_wall_banner",
    "_sign",
    "_wall_sign",
    "_hanging_sign",
    "_head",
    "_skull",
    "_candle",
    "_shulker_box",
    "_sapling",
    "_button",
    "_pressure_plate",
    "_fence",
    "_fence_gate",
    "_wall",
    "_trapdoor",
)

ORIENTATION_MAP = {
    "north": Orientation.NORTH,
    "south": Orientation.SOUTH,
    "east": Orientation.EAST,
    "west": Orientation.WEST,
    "up": Orientation.UP,
    "down": Orientation.DOWN,
    "x": Orientation.AXIS_X,
    "y": Orientation.AXIS_Y,
    "z": Orientation.AXIS_Z,
}


def classify_palette_entry(state_str: str) -> Tuple[SemanticRole, Orientation, MaterialGroup, bool, bool]:
    """Classify a single canonical block state into base (role, orientation, material, waterlogged, uncertain)."""
    base_name, props = parse_block_state(state_str)
    waterlogged = props.get("waterlogged") == "true"

    orient = Orientation.NONE
    if "facing" in props and props["facing"] in ORIENTATION_MAP:
        orient = ORIENTATION_MAP[props["facing"]]
    elif "axis" in props and props["axis"] in ORIENTATION_MAP:
        orient = ORIENTATION_MAP[props["axis"]]
    elif "half" in props:
        orient = Orientation.UP if props["half"] in ("top", "upper") else Orientation.DOWN
    elif "type" in props and props["type"] in ("top", "bottom"):
        orient = Orientation.UP if props["type"] == "top" else Orientation.DOWN

    if base_name.startswith(("legacy:", "unknown:")):
        return SemanticRole.UNKNOWN, orient, MaterialGroup.UNKNOWN, waterlogged, True

    if ":" in base_name:
        ns, short = base_name.split(":", 1)
        if ns != "minecraft":
            return SemanticRole.UNKNOWN, orient, MaterialGroup.UNKNOWN, waterlogged, True
    else:
        short = base_name

    if short in ("air", "cave_air", "void_air", "structure_void"):
        return SemanticRole.AIR, Orientation.NONE, MaterialGroup.NONE, False, False

    if short in FLUID_EXACT:
        return SemanticRole.FLUID, orient, MaterialGroup.EARTH_FLUID, True, False

    if short in TERRAIN_EXACT or short.endswith(("_ore", "_coral_block")):
        return SemanticRole.TERRAIN, orient, MaterialGroup.EARTH_FLUID, waterlogged, False

    if short.endswith("_leaves") or short in ("moss_block", "hay_block", "melon", "carved_pumpkin", "jack_o_lantern"):
        role = SemanticRole.TERRAIN if short.endswith("_leaves") else SemanticRole.DECOR
        return role, orient, MaterialGroup.VEGETATION, waterlogged, False

    if short in ("glass", "glass_pane", "tinted_glass", "iron_bars", "stained_glass", "stained_glass_pane") or short.endswith(
        ("_stained_glass", "_stained_glass_pane")
    ):
        mat = MaterialGroup.METAL_GEM if short == "iron_bars" else MaterialGroup.GLASS
        return SemanticRole.WINDOW, orient, mat, waterlogged, False

    if short.endswith("_door"):
        mat = MaterialGroup.METAL_GEM if short == "iron_door" else MaterialGroup.WOOD_PLANK
        return SemanticRole.DOOR, orient, mat, waterlogged, False

    if short in DECOR_EXACT or short.endswith(DECOR_SUFFIXES) or short.startswith("potted_"):
        role = SemanticRole.WATERLOGGED_STRUCT if waterlogged else SemanticRole.DECOR
        return role, orient, MaterialGroup.DECOR_MISC, waterlogged, False

    if short.endswith("_stairs"):
        mat = _guess_material_group(short)
        role = SemanticRole.WATERLOGGED_STRUCT if waterlogged else SemanticRole.STAIR
        return role, orient, mat, waterlogged, False

    if short.endswith("_slab"):
        mat = _guess_material_group(short)
        if waterlogged:
            return SemanticRole.WATERLOGGED_STRUCT, orient, mat, True, False
        if props.get("type") == "double":
            return SemanticRole.WALL, orient, mat, False, False
        return SemanticRole.ROOF, orient, mat, False, False

    mat = _guess_material_group(short)
    if mat != MaterialGroup.UNKNOWN:
        role = SemanticRole.WATERLOGGED_STRUCT if waterlogged else SemanticRole.WALL
        return role, orient, mat, waterlogged, False

    # Fallback for unfamiliar vanilla blocks not covered above (e.g., newer MC blocks)
    return SemanticRole.UNKNOWN, orient, MaterialGroup.UNKNOWN, waterlogged, True


def _guess_material_group(short: str) -> MaterialGroup:
    if any(k in short for k in ("prismarine", "quartz", "purpur")):
        return MaterialGroup.QUARTZ_PRISMARINE
    if any(k in short for k in ("cobble",)):
        return MaterialGroup.COBBLE
    if any(k in short for k in ("brick", "deepslate_tile")):
        return MaterialGroup.BRICK
    if any(k in short for k in ("terracotta", "concrete", "wool")):
        return MaterialGroup.TERRACOTTA_CONCRETE
    if any(k in short for k in ("log", "wood", "stem", "hyphae", "bark")):
        return MaterialGroup.WOOD_LOG
    if any(k in short for k in ("plank", "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "bamboo", "crimson", "warped")):
        return MaterialGroup.WOOD_PLANK
    if any(k in short for k in ("iron", "gold", "diamond", "emerald", "copper", "lapis", "redstone", "coal_block", "obsidian", "netherite")):
        return MaterialGroup.METAL_GEM
    if any(k in short for k in ("stone", "sandstone", "deepslate", "andesite", "granite", "diorite", "basalt", "blackstone", "tuff", "calcite", "amethyst")):
        return MaterialGroup.STONE
    return MaterialGroup.UNKNOWN


def project_semantic_view(structure: CanonicalStructure) -> SemanticView:
    """Compute a derived, context-refined SemanticView from CanonicalStructure."""
    n_pal = len(structure.palette)
    pal_role = np.zeros(n_pal, dtype=np.uint8)
    pal_orient = np.zeros(n_pal, dtype=np.uint8)
    pal_mat = np.zeros(n_pal, dtype=np.uint8)
    pal_water = np.zeros(n_pal, dtype=bool)
    pal_uncertain = np.zeros(n_pal, dtype=bool)

    for idx, entry in enumerate(structure.palette):
        r, o, m, wl, unc = classify_palette_entry(entry)
        pal_role[idx] = int(r)
        pal_orient[idx] = int(o)
        pal_mat[idx] = int(m)
        pal_water[idx] = wl
        pal_uncertain[idx] = unc

    blocks = structure.blocks
    role = pal_role[blocks]
    orient = pal_orient[blocks]
    mat = pal_mat[blocks]
    waterlogged = pal_water[blocks]
    uncertain = pal_uncertain[blocks]

    # Geometric context refinement:
    # 1. Ground-level structural blocks (y == 0) become FOUNDATION unless door/window/terrain/fluid/unknown.
    _, h, _ = blocks.shape
    if h > 0:
        ground_wall = role[:, 0, :] == int(SemanticRole.WALL)
        role[:, 0, :] = np.where(ground_wall, int(SemanticRole.FOUNDATION), role[:, 0, :])

    # 2. Sky-exposed stairs near upper half or with air directly above become ROOF; interior ones stay STAIR.
    is_stair = role == int(SemanticRole.STAIR)
    if np.any(is_stair) and h > 1:
        air_above = np.zeros_like(is_stair, dtype=bool)
        air_above[:, :-1, :] = role[:, 1:, :] == int(SemanticRole.AIR)
        air_above[:, -1, :] = True
        upper_half = np.arange(h)[None, :, None] >= max(1, h // 2)
        roof_stairs = is_stair & air_above & upper_half
        role[roof_stairs] = int(SemanticRole.ROOF)

    return SemanticView(
        role=role,
        orientation=orient,
        material_group=mat,
        is_waterlogged=waterlogged,
        is_uncertain_role=uncertain,
    )
