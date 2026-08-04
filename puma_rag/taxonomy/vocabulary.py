"""Curated PUMA vocabulary. Data only - no logic.

Each entry maps a canonical value to its surface aliases. Add new franchises
and technologies here as PUMA launches them; nothing else needs to change.
"""
from __future__ import annotations

# Brand tokens that are also ordinary English words. These match
# case-sensitively with letter guards on both sides, so only PUMA's own
# capitalisation counts as a brand mention.
#
# SUEDE/CRACK/Deviate were added after a real false positive: the generic
# shoe-care article eu_puma:how-to-deal-with-stinky-shoes was tagged
# franchises=["SUEDE"] purely from the prose "leather, and suede will all
# have their own unique ways of getting clean". Note that "Suede" is listed
# too: it is a separate alias of the same franchise, and leaving it
# case-insensitive would keep matching lowercase "suede" and defeat the fix.
CASE_SENSITIVE_TOKENS = frozenset(
    {"FUTURE", "ULTRA", "KING", "SUEDE", "Suede", "CRACK", "Deviate"}
)

FRANCHISES: dict[str, list[str]] = {
    "FUTURE": ["FUTURE"],
    "ULTRA": ["ULTRA"],
    "KING": ["KING"],
    "Deviate": ["Deviate"],
    "Fast-R": ["Fast-R"],
    "SUEDE": ["SUEDE", "Suede"],
    "CLYDE": ["CLYDE", "Clyde"],
    "CRACK": ["CRACK"],
    "H-Street": ["H-Street"],
    "Speedcat": ["Speedcat"],
    "Mostro": ["Mostro"],
    "Palermo": ["Palermo"],
}

TECHNOLOGIES: dict[str, list[str]] = {
    "NITRO": ["NITROFOAM", "NITRO™", "NITRO", "Nitro"],
    "NITROFOAM": ["NITROFOAM"],
    "PUMAGRIP": ["PUMAGRIP", "PumaGrip"],
    "ULTRAWEAVE": ["ULTRAWEAVE"],
    "PWRPLATE": ["PWRPLATE"],
    "FUZIONFIT": ["FUZIONFIT"],
    "GripControl Pro": ["GripControl Pro", "GripControl"],
    "TOTALTOUCH+": ["TOTALTOUCH+", "TOTALTOUCH"],
    "SPEEDSYSTEM": ["SPEEDSYSTEM"],
    "FastTrax": ["FastTrax"],
    "carbon plate": ["carbon plate", "carbon fibre plate", "carbon fiber plate"],
}

SPORTS: dict[str, list[str]] = {
    "HYROX": ["HYROX", "Hyrox"],
    "running": ["running", "runner"],
    "trail running": ["trail running", "trail run"],
    "road running": ["road running", "road run"],
    "marathon": ["marathon"],
    "football": ["football", "footballer"],
    "training": ["training", "workout"],
    "basketball": ["basketball"],
    "motorsport": ["motorsport", "Formula 1", "F1"],
    "ballet": ["ballet", "balletcore"],
    "golf": ["golf"],
    "athletics": ["track and field", "sprinting", "pole vault"],
}

PEOPLE: dict[str, list[str]] = {
    "Neymar Jr.": ["Neymar Jr.", "Neymar"],
    "Kai Havertz": ["Kai Havertz"],
    "Morgan Rogers": ["Morgan Rogers"],
    "Weston McKennie": ["Weston McKennie"],
    "Memphis Depay": ["Memphis Depay"],
    "Cody Gakpo": ["Cody Gakpo"],
    "Christian Pulisic": ["Christian Pulisic"],
    "Marc Cucurella": ["Marc Cucurella"],
    "Matthias Hartmann": ["Matthias Hartmann"],
    "Damion Perry": ["Damion Perry"],
    "Joanna Wietrzyk": ["Joanna Wietrzyk"],
    "Linda Meier": ["Linda Meier"],
    "Felix Streng": ["Felix Streng"],
    "Tommie Smith": ["Tommie Smith"],
    "John Carlos": ["John Carlos"],
    "Walt Frazier": ["Walt “Clyde” Frazier", "Walt Frazier"],
    "Rosé": ["Rosé"],
}
