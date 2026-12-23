"""Factorial training set for an independent conditional generator.

The generator sees the three attributes separately. An entire accessory /
setting pair is absent, for all coats and views, once per row and column.
The inventory and split are independent of the original Prism theme IDs.
"""

from pathlib import Path
from itertools import product

HERE = Path(__file__).resolve().parent
CACHE = HERE / "tmp"
COATS = (
    "snow white fluffy",
    "charcoal black short-haired",
    "vivid orange ginger tabby",
    "silver grey striped tabby",
)
GEAR = (
    "with bare upright ears and a tiny pink nose",
    "wearing a golden royal crown with peaked golden spikes and red gemstones",
    "wearing large black round eyeglasses with clear lenses over both eyes",
    "wearing a tall pointed purple wizard hat decorated with gold stars",
    "wearing a brown western cowboy hat with a curved wide brim",
    "wearing a large puffy white chef's toque on its head",
    "wearing big bright red DJ headphones with a red headband over its ears",
    "wearing a black pirate tricorn hat with a white skull and crossbones emblem",
)
WORLD = (
    "in outer space, a large striped ringed planet and bright stars in the dark blue sky",
    "on a tropical beach, palm trees, turquoise ocean and sand in the sunshine",
    "in a garden surrounded by big blooming pink roses and green leaves",
    "in an old library between stacks of books and tall wooden bookshelves",
    "in a snowy pine forest with white snowflakes falling from a pale blue sky",
    "in a field of large bright yellow sunflowers with dark centers",
    "among bright orange Halloween jack-o-lantern pumpkins at dusk",
    "in a futuristic city of glowing magenta and cyan neon skyscrapers at night",
)
STYLES = (
    "Charming colorful digital painting, soft fluffy fur and bright reflective eyes, storybook illustration.",
    "Polished three-dimensional cartoon render, rounded forms, large glossy eyes, fluffy fur and soft lighting.",
    "High quality close-up photograph, realistic soft fur, crisp eyes, dramatic natural light.",
    "Cute illustrated sticker artwork, bold dark outlines and bright flat colors, detailed expressive eyes.",
)
VIEWS = (
    "Facing us, looking at the viewer.",
    "Gentle three-quarter view, looking to the left.",
    "The kitten tilts its head with a curious expression.",
    "Looking up, front paws visible.",
)


def holdout(gear, world):
    return world == (3 * gear + 2) % 8


def combinations(test=False):
    return [
        (coat, gear, world)
        for coat, gear, world in product(range(4), range(8), range(8))
        if holdout(gear, world) == test
    ]


def prompt(attributes, style=0, view=0):
    coat, gear, world = attributes
    return (
        f"{STYLES[style]} A single adorable baby {COATS[coat]} kitten {GEAR[gear]}, "
        f"{WORLD[world]}. {VIEWS[view]} Centered chest-up portrait, the whole head and ears "
        "visible, both eyes open. The background fills the frame. No text."
    )
