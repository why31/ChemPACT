from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "fig5_panel_a_reference_preference_image2_v10.png"
OUTPUT = ROOT / "figures" / "fig5_panel_a_reference_preference_v12.png"

WHITE = (255, 255, 255)
DARK = (79, 89, 99)
YELLOW = (255, 233, 184)
MID = (249, 249, 245)
PALE_BLUE = (232, 243, 250)
AXIS_Y = 506
INSERT_X = 615
RIGHT_SHIFT = 190


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Use a common sans-serif font without assuming a Windows font path."""
    names = ("Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("Arial.ttf", "arial.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    x1, y = start
    x2, _ = end
    head = 10
    draw.line((x1, y, x2 - head, y), fill=DARK, width=3)
    draw.polygon(((x2, y), (x2 - head, y - 6), (x2 - head, y + 6)), fill=DARK)


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def draw_prompt(image: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    x0, x1 = 20, 190
    height = 190
    y0 = AXIS_Y - height // 2
    y1 = y0 + height

    gradient = Image.new("RGB", (x1 - x0 + 1, height + 1), WHITE)
    grad_draw = ImageDraw.Draw(gradient)
    for y in range(height + 1):
        p = y / height
        if p <= 0.5:
            color = lerp(YELLOW, MID, p / 0.5)
        else:
            color = lerp(MID, PALE_BLUE, (p - 0.5) / 0.5)
        grad_draw.line((0, y, gradient.width, y), fill=color)

    mask = Image.new("L", gradient.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, gradient.width - 1, gradient.height - 1), radius=14, fill=255)
    image.paste(gradient, (x0, y0), mask)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=14, outline=DARK, width=2)

    title_font = load_font(24, bold=True)
    body_font = load_font(30)
    draw.text((18, y0 - 42), "Constrained prompt", font=title_font, fill=DARK)
    draw.multiline_text(
        ((x0 + x1) // 2, AXIS_Y - 52),
        "Chemistry\nquestion",
        font=body_font,
        fill=DARK,
        anchor="mm",
        align="center",
        spacing=2,
    )
    draw.multiline_text(
        ((x0 + x1) // 2, AXIS_Y + 52),
        "Task\nconstraints",
        font=body_font,
        fill=DARK,
        anchor="mm",
        align="center",
        spacing=2,
    )


def cubic(p0, p1, p2, p3, steps=24):
    points = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        points.append(
            (
                round(u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]),
                round(u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]),
            )
        )
    return points


def draw_brace_and_output(draw: ImageDraw.ImageDraw) -> None:
    # A conventional right brace with one continuous centre cusp. The output
    # arrow begins exactly at the cusp, avoiding the former broken junction.
    x0 = 1325 + RIGHT_SHIFT
    x1 = 1342 + RIGHT_SHIFT
    cusp_x = x1 + 16
    top = cubic((x0, 360), (x0 + 12, 360), (x1, 368), (x1, 384))
    upper = [(x1, 384), (x1, 466)]
    upper_cusp = cubic((x1, 466), (x1, 487), (x1 + 8, 500), (cusp_x, AXIS_Y))
    lower_cusp = cubic((cusp_x, AXIS_Y), (x1 + 8, 512), (x1, 525), (x1, 546))
    lower = [(x1, 546), (x1, 628)]
    bottom = cubic((x1, 628), (x1, 644), (x0 + 12, 652), (x0, 652))
    points = top + upper[1:] + upper_cusp[1:] + lower_cusp[1:] + lower[1:] + bottom[1:]
    draw.line(points, fill=DARK, width=2, joint="curve")
    arrow(draw, (cusp_x - 2, AXIS_Y), (1405 + RIGHT_SHIFT, AXIS_Y))


def main() -> None:
    source = Image.open(SOURCE).convert("RGB")

    # Insert horizontal space only between the trace stack and the scoring
    # region. Everything to the right moves together, so its internal layout
    # and scale remain unchanged.
    image = Image.new("RGB", (source.width + RIGHT_SHIFT, source.height), WHITE)
    image.paste(source.crop((0, 0, INSERT_X, source.height)), (0, 0))
    image.paste(
        source.crop((INSERT_X, 0, source.width, source.height)),
        (INSERT_X + RIGHT_SHIFT, 0),
    )

    # Capture the generated Transformer and trace graphics before clearing the
    # old left-hand layout. They are moved without scaling so their typography
    # and line weights remain unchanged.
    llm_patch = source.crop((250, 275, 392, 646))
    trace_title_patch = source.crop((420, 267, 560, 350))
    trace_stack_patch = source.crop((438, 352, 560, 524))

    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 82), fill=WHITE)
    draw.rectangle((0, 200, 565, 710), fill=WHITE)
    draw.rectangle((88, 82, 835 + RIGHT_SHIFT, 210), fill=WHITE)
    draw.rectangle((560, 120, 619, 400), fill=WHITE)
    draw.rectangle((770 + RIGHT_SHIFT, 72, 1115 + RIGHT_SHIFT, 337), fill=WHITE)
    draw.rectangle((604, 0, 614, image.height), fill=WHITE)
    draw.rectangle((1356 + RIGHT_SHIFT, 0, 1365 + RIGHT_SHIFT, image.height), fill=WHITE)

    # Remove the complete old brace/arrow before drawing one continuous group.
    draw.rectangle((1320 + RIGHT_SHIFT, 300, 1412 + RIGHT_SHIFT, 680), fill=WHITE)

    draw_prompt(image, draw)

    llm_y = AXIS_Y - llm_patch.height // 2
    image.paste(llm_patch, (250, llm_y))

    trace_shift = 68
    image.paste(trace_title_patch, (420, 267 + trace_shift))
    image.paste(trace_stack_patch, (438, 352 + trace_shift))

    draw = ImageDraw.Draw(image)
    # Remove a tiny remnant of the original LLM-to-trace arrow retained at
    # the edge of the moved raster patch.
    draw.rectangle((390, 475, 425, 492), fill=WHITE)
    arrow(draw, (190, AXIS_Y), (251, AXIS_Y))
    arrow(draw, (392, AXIS_Y), (442, AXIS_Y))

    fork_x = 735
    constrained_y = 421
    unconstrained_y = 610
    arrow(draw, (557, AXIS_Y), (fork_x, AXIS_Y))
    draw.line((fork_x, constrained_y, fork_x, unconstrained_y), fill=DARK, width=3)
    arrow(draw, (fork_x, constrained_y), (626 + RIGHT_SHIFT, constrained_y))
    arrow(draw, (fork_x, unconstrained_y), (626 + RIGHT_SHIFT, unconstrained_y))

    label_font = load_font(24)
    label = "For each trace"
    bbox = draw.textbbox((0, 0), label, font=label_font)
    label_centre = (557 + fork_x) // 2
    draw.text(
        (label_centre - (bbox[2] - bbox[0]) // 2, AXIS_Y - 39),
        label,
        font=label_font,
        fill=DARK,
    )

    draw_brace_and_output(draw)

    # Crop symmetrically around the shared horizontal visual axis.
    image = image.crop((0, 210, image.width, 802))
    image.save(OUTPUT, quality=100)
    print(OUTPUT)


if __name__ == "__main__":
    main()
