from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "fig5_panel_a_reference_preference_image2_v10.png"
OUTPUT = ROOT / "figures" / "fig5_panel_a_reference_preference_v11.png"

WHITE = (255, 255, 255)
DARK = (79, 89, 99)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Use Arial when available and a Pillow fallback elsewhere."""
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    """Draw a restrained horizontal process arrow."""
    x1, y = start
    x2, _ = end
    head = 10
    draw.line((x1, y, x2 - head, y), fill=DARK, width=3)
    draw.polygon(((x2, y), (x2 - head, y - 6), (x2 - head, y + 6)), fill=DARK)


def main() -> None:
    image = Image.open(SOURCE).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Remove stage headings, stage separators, the duplicated scoring inputs,
    # and the long prompt/trace reuse loop. The lower scoring and preference
    # regions are retained pixel-for-pixel.
    draw.rectangle((0, 0, image.width, 82), fill=WHITE)
    draw.rectangle((88, 82, 835, 210), fill=WHITE)
    draw.rectangle((96, 140, 119, 222), fill=WHITE)
    draw.rectangle((560, 120, 619, 400), fill=WHITE)
    draw.rectangle((770, 72, 1115, 337), fill=WHITE)
    draw.rectangle((604, 0, 614, image.height), fill=WHITE)
    draw.rectangle((1356, 0, 1365, image.height), fill=WHITE)

    # Clear the original separator-crossing arrow before reconnecting the
    # score brace to the unchanged preference equation.
    draw.rectangle((1343, 492, 1412, 520), fill=WHITE)
    arrow(draw, (1337, 506), (1405, 506))

    # Each sampled trace is paired with both fixed reference answers.
    trace_y = 457
    fork_x = 597
    constrained_y = 421
    unconstrained_y = 610
    draw.line((557, trace_y, fork_x, trace_y), fill=DARK, width=3)
    draw.line((fork_x, constrained_y, fork_x, unconstrained_y), fill=DARK, width=3)
    arrow(draw, (fork_x, constrained_y), (626, constrained_y))
    arrow(draw, (fork_x, unconstrained_y), (626, unconstrained_y))

    font = load_font(24)
    label = "For each trace"
    bbox = draw.textbbox((0, 0), label, font=font)
    label_x = 719 - (bbox[2] - bbox[0]) // 2
    draw.text((label_x, 306), label, font=font, fill=DARK)

    # Tighten the composition after deleting the stage framework while
    # preserving all horizontal coordinates and relative scoring geometry.
    image = image.crop((0, 118, image.width, 760))
    image.save(OUTPUT, quality=100)
    print(OUTPUT)


if __name__ == "__main__":
    main()
