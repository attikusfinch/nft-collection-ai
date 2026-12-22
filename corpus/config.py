"""Balanced scene and coat IDs are identical to the TON collection."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.getenv("CATS_OUTPUT", r"E:\StudioCats\klein-20261222")).resolve()
MODELS = Path(
    os.getenv("CATS_KLEIN", ROOT.parents[1] / "aurora-128" / "klein")
).resolve()
THEMES = [i for i in range(63) if i // 3 != 5]
COATS = ["pure white fluffy", "inky black short-haired", "ginger orange tabby"]
SCENES = [
    "reclining on its side on a rumpled quilt, head resting low on its paws, body stretched out horizontally",
    "sitting upright on a garden step with its front paws together and its tail wrapped around them",
    "standing on all four paws on a path, torso seen from the side, a front paw lifted mid-stride, head turned to camera",
    "on the cratered surface of the moon with a large glowing blue Earth suspended behind one ear in black space, dusty moon rocks in the foreground",
    "eating from a large ceramic bowl of kibble, chin just above the bowl, visible food and a pink tongue",
    None,
    "as a pirate captain in a black leather tricorn hat with a white skull and crossbones emblem, aboard a wooden ship at sea",
    "wearing an oversized white pastry chef toque behind a frosted cake in a bakery, flour on the paws",
    "wearing large padded DJ headphones over its ears at a mixing desk, neon record studio",
    "among stacks of open books in an old library, shelves packed with volumes, an antique reading lamp",
    "peeking over the curved rim of a woven wicker basket overflowing with daisies in a spring garden",
    "wearing a chunky knitted winter scarf in fresh falling snow under a frosted pine tree",
    "wearing a small golden royal crown with distinct jeweled spikes, a velvet mantle, dark palace drapery",
    "in a tall pointed wizard hat embroidered with stars, tiny glowing sparks over a magic book",
    "inside a round white astronaut helmet with a clear visor and a bulky spacesuit, dark outer space",
    "under a wide straw sun hat nestled between giant sunflowers with dark round centers in a summer field",
    "wearing a brown cowboy hat with curled side brims and a paisley bandana in a wild west ranch",
    "beside a glowing orange jack-o-lantern with carved triangle eyes and a toothy grin, autumn leaves at night",
    "wearing a pair of small round wire spectacles over both eyes like a professor, textured backdrop",
    "wearing a wreath of pink roses among masses of blooming rose petals in a fragrant garden",
    "peeking over a brown corrugated cardboard box with open folding flaps, front paws gripping the rim",
]
VIEWS = [
    "Eye level, looking toward the viewer, expressive wide eyes, bright overcast daylight.",
    "Head tilted to the left, ears pricked, framing slightly off-center. Warm rim light, soft shadows.",
    "Three-quarter view from the right, glancing back at us. Crisp whiskers in a shaft of window light.",
    "Low angle, chin raised curiously, dappled afternoon light, one paw close to the camera.",
    "Camera just above the kitten, looking up into the lens, round cheeks, diffused silver light.",
    "Cheerful candid photograph with mouth slightly open, bright catchlights, shallow depth of field.",
    "Full torso turned sideways with head facing the viewer, long tail visible. Soft morning light.",
    "Slight diagonal composition, head cocked playfully to the right, wind through the fur, golden hour.",
    "Near frontal pose with a calm serious gaze, fine art studio lighting, high contrast silhouette.",
    "A mischievous wide-eyed look toward the left, face on the right third, warm evening atmosphere.",
    "Close-up fairytale book illustration in detailed gouache, gentle expression, textured brushwork.",
    "Looking right from the left side of the composition, big bright eyes, moody cinematic light.",
]


# The first 48 rounds used the same portraits for all three coats. Very dark
# coats behind spectacles need a brighter key light and a more frontal head.
EYEWEAR_START = 48
EYEWEAR_VIEWS = [
    "One paw on an open blue notebook at a classroom desk, pale yellow wall.",
    "Peeking over a green hardcover book on a sunlit library table, ears upright.",
    "Head slightly tilted, perched on a red velvet chair, old study in the distance.",
    "Looking up at the camera from a white pillow beside a window, pink blanket.",
    "Sitting beside a brass globe on a desk, one paw raised, blue background.",
    "On a stack of red books under a reading lamp, head tilted to the other side.",
    "Resting front paws on an oak desk with a white quill in a ceramic ink pot.",
    "Seated upright on a mint armchair by a patterned curtain, wearing a bow tie.",
    "Chin resting on a book, warm light through classroom windows, a pencil nearby.",
    "Peering over an atlas beside a houseplant, ears pricked, tiny white collar.",
    "Windblown whiskers, paws on the windowsill, blurred yellow leaves outside.",
    "Relaxing on a striped cushion by a glass of milk, wide curious gaze.",
]


def eyewear_texts():
    return [
        f"{style} One baby black kitten with soft charcoal-black fur, looking straight into the camera "
        "wearing delicate round gold wire glasses with clear transparent lenses. Both bright eyes, "
        "nose and cheeks fully visible. Large round kitten face in the middle, white whiskers. "
        f"{view} Bright diffused frontal lighting reveals the dark fur. No text."
        for style in [
            "Crisp close-up photograph.",
            "Charming detailed watercolor painting.",
        ]
        for view in EYEWEAR_VIEWS
    ]


def texts():
    return [
        f"A single adorable {COATS[t % 3]} kitten {SCENES[t // 3]}. {view} "
        "The whole feline face is large, well lit and sharply focused. Soft natural fur, two clear eyes, no lettering."
        for view in VIEWS
        for t in THEMES
    ]
