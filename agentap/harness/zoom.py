#!/usr/bin/env python3
"""Image tool for the Codex tracking agent; runs in the sandbox on its Python (3.9+, Pillow; `match` also OpenCV).

Every view is written to views/ and printed as one JSON line; open it with the view_image tool. Coordinates are
native pixels of the image named (reference or target): origin at the top-left, x right, y down. Views carry a grid
labelled in those coordinates, so positions can be read straight off them (python3 zoom.py -h lists the commands).

Looking:
  python3 zoom.py info
  python3 zoom.py marks                                            # red marks in the reference, with exact centres
  python3 zoom.py view target --center 640 360 --size 200 [--enhance auto|bright|gamma|edges|gray]
  python3 zoom.py view target --box 0 0 1280 720                   # any rectangle (whole image = overview)
  python3 zoom.py view target --center 640 360 --size 120 --mark 652 371     # draw a candidate to check it
  python3 zoom.py compare --ref 412 230 --tgt 655 371 --size 96    # same-scale crops side by side
  python3 zoom.py overlay --ref 412 230 --tgt 655 371 --size 96    # the two crops blended and checkered
Optional temporal inspection (enabled by the session config):
  python3 zoom.py frames                                           # available intermediate frame indices; no view
  python3 zoom.py frame 15 [--center 640 360 --size 200]              # one view, sharing the normal view budget
Both images in one view, each side zoomed on its own:
  python3 zoom.py pair                                             # the two whole images side by side
  python3 zoom.py pair --ref 412 230 --ref-size 300 --tgt 655 371 --tgt-size 420
  python3 zoom.py pair --ref-box 300 150 520 310 --tgt-box 500 250 800 480
  python3 zoom.py pair --ref 412 230 --ref-size 96 --tgt 655 371 --tgt 700 360 --tgt-size 96   # up to 4 candidates
  python3 zoom.py pair --ref 412 230 --tgt 655 371 --tgt-size 96 --align RX RY TX TY --align ...  # reference resampled
Geometry from landmarks you choose:
  python3 zoom.py fit --pair RX RY TX TY --pair ... --point X Y [--model affine|homography]
Appearance matching:
  python3 zoom.py match --ref 412 230 --size 48 --search X0 Y0 X1 Y1 [--method template|sift]
Staged workflow only (the harness's `workflow: staged`): stage 1 allows overview views alone, then
  python3 zoom.py commit X Y            # (or: commit occluded) your first answer; it ends stage 1 and shows, in one
                                        # view, where two automatic matchers put A (stage 2)
and stage 3 allows every command, including
  python3 zoom.py check --ref 412 230 --tgt 655 371 --size 64   # compare and overlay in one view
With stages' reference_first, stage 1 also allows close views of the reference and requires, before commit,
  python3 zoom.py surface "the trees behind the rider, just past the vest's edge"   # what A's exact centre is on
"""
import argparse
import base64
import hashlib
import json
import math
import os
import sys
import zipfile

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

MAX_VIEWS = 0             # views this tool will render; set by the harness (0: no limit)
FILES = {}                # set by the harness: {"reference": "<file>", "target": "<file>"}, the request's own images
STAGES = None             # set by the harness for workflow: staged: {"coarse_views", "refine_views", "min_fraction",
                          # "sealed"}; sealed holds the matchers' points, which `candidates` opens after `commit`
TEMPORAL = None           # optional {"archive", "reference_frame", "target_frame", "width", "height", "frames"};
                          # frames maps allowed intermediate indices (strings) to image members in the archive
STATE = ".stage"          # commit.json: the coarse answer and the views made before it; surface.json: the named surface
OUT_SIDE = 768            # longer side of a rendered view, before the margin
MARGIN = 34               # room for the tick labels
VIEWS = "views"
CYAN, ORANGE, YELLOW, MAGENTA = (0, 200, 255), (255, 140, 0), (255, 215, 0), (230, 60, 230)


def find(name):
    if FILES:                 # only the request's images, never another file of the same name
        if name not in FILES:
            sys.exit(f"no image named {name!r}; use reference or target")
        return FILES[name]
    for ext in (".png", ".jpg", ".jpeg"):
        if os.path.exists(name + ext):
            return name + ext
    sys.exit(f"no image named {name!r} here; use reference or target")


def load(name):
    with Image.open(find(name)) as im:
        return im.convert("RGB")


def nice_step(span, ticks=8):
    raw = span / ticks
    power = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    for k in (1, 2, 5, 10):
        if k * power >= raw:
            return max(1, int(k * power)) if k * power >= 1 else k * power
    return 10 * power


def clamp_box(box, size):
    w, h = size
    x0, y0, x1, y1 = box
    if x1 - x0 < 4 or y1 - y0 < 4:
        sys.exit("box too small (at least 4 x 4 pixels)")
    dx = -min(0, x0) - max(0, x1 - w)        # keep the requested size by shifting the box back inside the image
    dy = -min(0, y0) - max(0, y1 - h)
    x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def enhanced(image, mode):
    if not mode:
        return image
    if mode == "auto":
        return ImageOps.autocontrast(image, cutoff=1)
    if mode == "bright":
        return ImageOps.autocontrast(ImageOps.equalize(image), cutoff=1)
    if mode == "gamma":
        return image.point(lambda v: round(255 * (v / 255) ** 0.5))
    if mode == "edges":
        return ImageOps.autocontrast(image.convert("L").filter(ImageFilter.FIND_EDGES)).convert("RGB")
    if mode == "gray":
        return ImageOps.autocontrast(image.convert("L")).convert("RGB")
    sys.exit(f"unknown --enhance {mode}")


def draw_cross(draw, px, py, color, r=9):
    for c, width in (((255, 255, 255, 230), 5), (color + (255,), 2)):
        draw.line([(px - r, py), (px - 3, py)], fill=c, width=width)
        draw.line([(px + 3, py), (px + r, py)], fill=c, width=width)
        draw.line([(px, py - r), (px, py - 3)], fill=c, width=width)
        draw.line([(px, py + 3), (px, py + r)], fill=c, width=width)


def render(image, box, marks=(), mode=None, color=CYAN, grid_origin=(0, 0), side=OUT_SIDE):
    """Crop `box` (native pixels), scale its longer side to `side`, add a native-coordinate grid and optional marks
    (x, y[, color[, label]])."""
    x0, y0, x1, y1 = box
    crop = enhanced(image.crop((int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1)))), mode)
    cx0, cy0 = math.floor(x0), math.floor(y0)
    scale = side / max(crop.width, crop.height)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    view = crop.resize(size, Image.NEAREST if scale >= 4 else Image.LANCZOS)
    canvas = Image.new("RGB", (size[0] + MARGIN, size[1] + MARGIN), (255, 255, 255))
    canvas.paste(view, (MARGIN, MARGIN))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default()
    to_px = lambda vx, vy: (MARGIN + (vx - cx0) * scale, MARGIN + (vy - cy0) * scale)
    step = nice_step(max(crop.width, crop.height))
    gx = math.ceil((cx0 - grid_origin[0]) / step) * step + grid_origin[0]
    while gx <= cx0 + crop.width:
        px, _ = to_px(gx, 0)
        draw.line([(px, MARGIN), (px, MARGIN + size[1])], fill=(0, 255, 255, 90), width=1)
        draw.text((px + 2, 2), f"{gx - grid_origin[0]:g}", fill=(0, 0, 0), font=font)
        gx += step
    gy = math.ceil((cy0 - grid_origin[1]) / step) * step + grid_origin[1]
    while gy <= cy0 + crop.height:
        _, py = to_px(0, gy)
        draw.line([(MARGIN, py), (MARGIN + size[0], py)], fill=(0, 255, 255, 90), width=1)
        draw.text((2, py + 2), f"{gy - grid_origin[1]:g}", fill=(0, 0, 0), font=font)
        gy += step
    for mark in marks:
        mx, my = mark[:2]
        px, py = to_px(mx, my)
        draw_cross(draw, px, py, mark[2] if len(mark) > 2 else color)
        if len(mark) > 3 and mark[3]:                  # a candidate's number beside its cross
            box = draw.textbbox((px + 11, py - 15), str(mark[3]), font=font)
            draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(255, 255, 255, 230))
            draw.text((px + 11, py - 15), str(mark[3]), fill=(0, 0, 0), font=font)
    return canvas, scale


def views_made():
    return len([f for f in os.listdir(VIEWS) if f.endswith(".png")]) if os.path.isdir(VIEWS) else 0


def with_candidates():
    """The staged workflow shows the matchers' candidates after commit, unless the harness sealed none (the ablation)."""
    return bool(STAGES and STAGES.get("sealed"))


def refine_stage():
    return "stage 3" if with_candidates() else "stage 2"


def committed():
    """The staged workflow's coarse answer (stage 1 is over), or None."""
    path = os.path.join(STATE, "commit.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def staged_budget(kind):
    """The staged workflow's view budget: stage 1 and stage 3 each have their own; the candidates view is extra."""
    done = committed()
    if done is None:
        limit = STAGES["coarse_views"] + (STAGES.get("reference_views", 2) if STAGES.get("reference_first") else 0)
        if views_made() >= limit:
            return (f"stage 1 allows {limit} views; give your coarse point now: "
                    f"python3 zoom.py commit X Y (or commit occluded)")
    elif kind != "candidates":
        refine = views_made() - done["views_before"] - done.get("candidate_views", 0)
        if refine >= STAGES["refine_views"]:
            return f"the {refine_stage()} budget of {STAGES['refine_views']} views is used up; give your answer now"
    return None


def require_stage3(command):
    """In the staged workflow, the commands for close checks come after the first answer."""
    if STAGES and committed() is None:
        shows = " (which also shows the matchers' candidates)" if with_candidates() else ""
        sys.exit(f"`{command}` belongs to {refine_stage()}: first give your first answer with python3 zoom.py commit "
                 f"X Y{shows} or commit occluded")


def save(canvas, stem, *, optional=False, kind=None):
    os.makedirs(VIEWS, exist_ok=True)
    index = views_made() + 1
    if STAGES:
        refused = staged_budget(kind)
        if refused:
            if optional:
                return None
            sys.exit(refused)
    elif MAX_VIEWS and index > MAX_VIEWS:
        if optional:
            return None
        sys.exit(f"the view budget of {MAX_VIEWS} is used up; give your answer now")
    path = os.path.join(VIEWS, f"{index:02d}_{stem}.png")
    canvas.save(path)
    return path


def square(center, side, size):
    half = side / 2
    return clamp_box((center[0] - half, center[1] - half, center[0] + half, center[1] + half), size)


def side_by_side(panels, labels):
    gap = 12
    out = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), max(p.height for p in panels) + 18),
                    (255, 255, 255))
    draw = ImageDraw.Draw(out)
    x = 0
    for label, panel in zip(labels, panels):
        out.paste(panel, (x, 18))
        draw.text((x + MARGIN, 3), label, fill=(0, 0, 0), font=ImageFont.load_default())
        x += panel.width + gap
    return out


# --- looking -------------------------------------------------------------------------------------------------------

def cmd_info(args):
    for name in ("reference", "target"):
        im = load(name)
        print(json.dumps({"image": name, "file": find(name), "width": im.width, "height": im.height}))


def cmd_marks(args):
    """Connected groups of strongly red pixels in the reference, largest first (the crosshair, its label, the inset)."""
    im = load("reference")
    w, h = im.size
    pixels = im.load()
    red = set()
    for y in range(h):
        for x in range(w):
            r, g, b = pixels[x, y]
            if r > 170 and g < 90 and b < 90 and r - max(g, b) > 110:
                red.add((x, y))
    groups = []
    while red:
        stack = [red.pop()]
        members = []
        while stack:
            x, y = stack.pop()
            members.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbour = (x + dx, y + dy)
                    if neighbour in red:
                        red.remove(neighbour)
                        stack.append(neighbour)
        if len(members) >= 12:
            xs, ys = [p[0] for p in members], [p[1] for p in members]
            # the bounding-box centre: the crosshair is drawn symmetric about the marked pixel
            groups.append({"pixels": len(members), "bbox": [min(xs), min(ys), max(xs), max(ys)],
                           "center": [round((min(xs) + max(xs)) / 2, 1), round((min(ys) + max(ys)) / 2, 1)],
                           "centroid": [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)]})
    groups.sort(key=lambda g: -g["pixels"])
    for g in groups[:8]:
        print(json.dumps(g))
    print(json.dumps({"note": "the main crosshair is the ring with arms near the label A, outside the inset panel; "
                              "its bbox centre is the marked pixel. Check it with a view before relying on it."}))


def cmd_view(args):
    im = load(args.image)
    if args.box:
        box = clamp_box(tuple(args.box), im.size)
    elif args.center:
        box = square(args.center, args.size, im.size)
    else:
        box = (0, 0, im.width, im.height)
    close_reference = bool(STAGES and STAGES.get("reference_first") and args.image == "reference")
    if STAGES and committed() is None and not close_reference:   # stage 1: overviews only (with reference_first,
        need = STAGES["min_fraction"]                             # except views of the reference)
        if box[2] - box[0] < need * im.width - 1 or box[3] - box[1] < need * im.height - 1:
            sys.exit(f"stage 1 views must show at least {need:.0%} of the image each way (at least "
                     f"{math.ceil(need * im.width)} x {math.ceil(need * im.height)} of {im.width} x {im.height}); "
                     f"close zooms come in {refine_stage()}, after python3 zoom.py commit")
    canvas, scale = render(im, box, [tuple(m) for m in args.mark], args.enhance)
    path = save(canvas, args.image)
    print(json.dumps({"view": path, "image": args.image, "box": [round(v, 1) for v in box],
                      "magnification": round(scale, 2), "marks": args.mark, "enhance": args.enhance}))


def temporal_context():
    """Validate the host's whitelist; commands never accept archive names or image paths from the agent."""
    if TEMPORAL is None:
        sys.exit("temporal inspection is disabled for this session")
    try:
        context = TEMPORAL
        for key in ("reference_frame", "target_frame", "width", "height"):
            if type(context[key]) is not int:
                raise ValueError
        reference, target = context["reference_frame"], context["target_frame"]
        if min(reference, target) < 0 or min(context["width"], context["height"]) < 1:
            raise ValueError
        archive = context["archive"]
        if not isinstance(archive, str) or not archive or os.path.basename(archive) != archive:
            raise ValueError
        frames = context["frames"]
        if not isinstance(frames, dict):
            raise ValueError
        for index, member in frames.items():
            if (not isinstance(index, str) or str(int(index)) != index
                    or not min(reference, target) < int(index) < max(reference, target)):
                raise ValueError
            if not isinstance(member, str) or not member or member.startswith("/") or ".." in member.split("/"):
                raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        sys.exit("invalid temporal frame context")
    return context


def temporal_metadata(context):
    return {key: context[key] for key in ("reference_frame", "target_frame", "width", "height")}


def cmd_frames(args):
    context = temporal_context()
    print(json.dumps({"source": "temporal", **temporal_metadata(context),
                      "available_frames": sorted(map(int, context["frames"])),
                      "note": "Frame indices are native video indices. Each frame command spends one shared view; "
                              "in the staged workflow, inspect frames only after commit."}))


def cmd_frame(args):
    context = temporal_context()
    require_stage3("frame")
    member = context["frames"].get(str(args.index))
    if member is None:
        sys.exit(f"frame {args.index} is not an available intermediate frame; use python3 zoom.py frames")
    coordinates = list(args.center or ()) + list(args.box or ()) + [v for point in args.mark for v in point]
    if args.size is not None:
        coordinates.append(args.size)
        if args.center is None:
            sys.exit("--size requires --center")
    if not all(math.isfinite(v) for v in coordinates):
        sys.exit("frame coordinates and size must be finite")
    try:
        with zipfile.ZipFile(context["archive"]) as archive:
            with archive.open(member) as data, Image.open(data) as image:
                if image.size != (context["width"], context["height"]):
                    sys.exit("intermediate frame dimensions do not match the temporal context")
                im = image.convert("RGB")
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, RuntimeError):
        sys.exit(f"could not load available intermediate frame {args.index}")
    if args.box:
        box = clamp_box(tuple(args.box), im.size)
    elif args.center:
        box = square(args.center, args.size if args.size is not None else 200, im.size)
    else:
        box = (0, 0, im.width, im.height)
    canvas, scale = render(im, box, [tuple(m) for m in args.mark], args.enhance)
    label = f"frame {args.index} (reference {context['reference_frame']}; target {context['target_frame']})"
    # Even a narrow vertical crop must show its frame identity without truncating the header.
    label_width = ImageDraw.Draw(canvas).textbbox((0, 0), label, font=ImageFont.load_default())[2]
    if canvas.width < MARGIN + label_width + 4:
        padded = Image.new("RGB", (MARGIN + label_width + 4, canvas.height), "white")
        padded.paste(canvas, (0, 0))
        canvas = padded
    canvas = side_by_side([canvas], [label])
    path = save(canvas, f"temporal_frame_{args.index}")
    print(json.dumps({"view": path, "source": "temporal", "frame_index": args.index, **temporal_metadata(context),
                      "label": label, "box": [round(v, 1) for v in box], "magnification": round(scale, 2),
                      "rendered_size": list(canvas.size), "grid": "native frame pixels",
                      "grid_origin": [0, 0], "at": [MARGIN, MARGIN + 18],
                      "marks": args.mark, "enhance": args.enhance}))


def crops(args):
    ref, tgt = load("reference"), load("target")
    rbox, tbox = square(args.ref, args.size, ref.size), square(args.tgt, args.size, tgt.size)
    return ref, tgt, rbox, tbox


def cmd_compare(args):
    require_stage3("compare")
    ref, tgt, rbox, tbox = crops(args)
    marks = [] if args.no_marks else None
    a, _ = render(ref, rbox, marks if marks is not None else [tuple(args.ref)], args.enhance)
    b, _ = render(tgt, tbox, marks if marks is not None else [tuple(args.tgt)], args.enhance)
    path = save(side_by_side([a, b], ["reference", "target"]), "compare")
    print(json.dumps({"view": path, "reference_box": [round(v, 1) for v in rbox], "target_box": [round(v, 1) for v in tbox]}))


def centered_crop(image, center, side):
    """Keep the query at the crop centre, including at image edges; hatch pixels outside the image."""
    x0, y0 = center[0] - side / 2, center[1] - side / 2
    box = (x0, y0, x0 + side, y0 + side)
    transform = (1, 0, x0, 0, 1, y0)
    crop = image.transform((side, side), Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR)
    valid = Image.new("L", image.size, 255).transform((side, side), Image.Transform.AFFINE, transform,
                                                    Image.Resampling.NEAREST)
    padding = Image.new("RGB", (side, side), (230, 230, 230))
    draw = ImageDraw.Draw(padding)
    for offset in range(-side, side, 8):
        draw.line([(offset, 0), (offset + side, side)], fill=(160, 160, 160), width=1)
    return Image.composite(crop, padding, valid), box


def cmd_overlay(args):
    """The two same-size crops, centred on the two points, blended 50/50 and as a checkerboard: if the points
    correspond, structure lines up across the seams."""
    require_stage3("overlay")
    side = int(round(args.size))
    if side < 4:
        sys.exit("box too small (at least 4 x 4 pixels)")
    a, rbox = centered_crop(load("reference"), args.ref, side)
    b, tbox = centered_crop(load("target"), args.tgt, side)
    blend = Image.blend(a, b, 0.5)
    cells = max(2, side // 6)
    mask = Image.new("L", (side, side), 0)
    md = ImageDraw.Draw(mask)
    for i in range(0, side, cells):
        for j in range(0, side, cells):
            if (i // cells + j // cells) % 2:
                md.rectangle([i, j, i + cells - 1, j + cells - 1], fill=255)
    checker = Image.composite(b, a, mask)
    panels = []
    for im in (blend, checker):
        canvas, _ = render(im, (0, 0, side, side), [(side / 2, side / 2)], grid_origin=(side / 2, side / 2))
        panels.append(canvas)
    path = save(side_by_side(panels, ["blend (offsets from each centre)", "checkerboard"]), "overlay")
    print(json.dumps({"view": path, "reference_box": [round(v, 1) for v in rbox], "target_box": [round(v, 1) for v in tbox],
                      "note": "grid labels are pixel offsets from each query (0, 0); hatched pixels are outside the image"}))


def cmd_check(args):
    """A candidate against A in one view: the two same-size crops side by side (top) and blended / checkered (bottom)."""
    require_stage3("check")
    ref, tgt, rbox, tbox = crops(args)
    a, _ = render(ref, rbox, [tuple(args.ref)], args.enhance)
    b, _ = render(tgt, tbox, [tuple(args.tgt)], args.enhance)
    side = int(round(args.size))
    ca, _ = centered_crop(ref, args.ref, side)
    cb, _ = centered_crop(tgt, args.tgt, side)
    cells = max(2, side // 6)
    mask = Image.new("L", (side, side), 0)
    md = ImageDraw.Draw(mask)
    for i in range(0, side, cells):
        for j in range(0, side, cells):
            if (i // cells + j // cells) % 2:
                md.rectangle([i, j, i + cells - 1, j + cells - 1], fill=255)
    lower = [render(im, (0, 0, side, side), [(side / 2, side / 2)], grid_origin=(side / 2, side / 2))[0]
             for im in (Image.blend(ca, cb, 0.5), Image.composite(cb, ca, mask))]
    top, bottom = side_by_side([a, b], ["reference", "target"]), side_by_side(lower, ["blend (offsets from each centre)", "checkerboard"])
    out = Image.new("RGB", (max(top.width, bottom.width), top.height + 12 + bottom.height), (255, 255, 255))
    out.paste(top, (0, 0))
    out.paste(bottom, (0, top.height + 12))
    path = save(out, "check")
    print(json.dumps({"view": path, "reference_box": [round(v, 1) for v in rbox], "target_box": [round(v, 1) for v in tbox],
                      "note": "top: the two crops at the same scale; bottom: blended and checkered, grid labels are "
                              "offsets from each point: if the points correspond, structure lines up across the seams"}))


def similarity_or_affine(pairs):
    """(a, b, c, d, e, f) of x' = a x + b y + c, y' = d x + e y + f from landmark pairs (rx, ry, tx, ty): a similarity
    (scale, rotation, shift) from two pairs, an affine map from three or more."""
    if len(pairs) < 2:
        sys.exit("--align needs at least 2 landmark pairs")
    if len(pairs) == 2:
        rows, rhs = [], []
        for rx, ry, tx, ty in pairs:
            rows += [[rx, -ry, 1, 0], [ry, rx, 0, 1]]
            rhs += [tx, ty]
        a, b, c, f = solve(rows, rhs)
        return a, -b, c, b, a, f
    rows, rhs = [], []
    for rx, ry, tx, ty in pairs:
        rows += [[rx, ry, 1, 0, 0, 0], [0, 0, 0, rx, ry, 1]]
        rhs += [tx, ty]
    return tuple(solve(rows, rhs))


def aligned_reference(ref, transform, point, side):
    """The reference resampled into target coordinates: a side x side square centred where `point` maps, and that
    square's box in target coordinates."""
    a, b, c, d, e, f = transform
    det = a * e - b * d
    if abs(det) < 1e-9:
        sys.exit("the landmarks give a degenerate transform; choose spread-out pairs")
    ia, ib, id_, ie = e / det, -b / det, -d / det, a / det          # the inverse, target -> reference
    ic, if_ = -(ia * c + ib * f), -(id_ * c + ie * f)
    ux, uy = a * point[0] + b * point[1] + c, d * point[0] + e * point[1] + f
    x0, y0 = ux - side / 2, uy - side / 2
    coefficients = (ia, ib, ia * x0 + ib * y0 + ic, id_, ie, id_ * x0 + ie * y0 + if_)
    size = int(round(side))
    image = ref.transform((size, size), Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR)
    valid = Image.new("L", ref.size, 255).transform((size, size), Image.Transform.AFFINE, coefficients,
                                                    Image.Resampling.NEAREST)
    padding = Image.new("RGB", (size, size), (230, 230, 230))
    return Image.composite(image, padding, valid), (x0, y0, x0 + side, y0 + side), (ux, uy)


def cmd_pair(args):
    """The reference and the target in one view, each side zoomed on its own: the whole image, a box, or a square
    around a point. The target side holds one region or up to four candidates, numbered. --align resamples the
    reference side to the target's scale and orientation."""
    require_stage3("pair")
    ref, tgt = load("reference"), load("target")
    tgt_size = args.tgt_size or args.ref_size
    candidates = [tuple(p) for p in args.tgt]
    if len(candidates) > 4:
        sys.exit("at most 4 candidates (--tgt) in one pair; make another pair for the rest")
    extra = {}
    if args.align:
        if not args.ref:
            sys.exit("--align needs --ref, the reference point to map")
        image, abox, mapped = aligned_reference(ref, similarity_or_affine([tuple(p) for p in args.align]), args.ref, tgt_size)
        side = image.width
        marks = [] if args.no_marks else [(side / 2, side / 2)]
        left, _ = render(image, (0, 0, side, side), marks, args.enhance, grid_origin=(side / 2, side / 2))
        reference = {"name": "reference, aligned to the target (grid: offsets from A)", "image": "reference_aligned",
                     "box": [round(v, 1) for v in abox], "scale": round(OUT_SIDE / side, 3)}
        extra["mapped_A"] = [round(mapped[0], 1), round(mapped[1], 1)]
    else:
        if args.ref_box:
            rbox = clamp_box(tuple(args.ref_box), ref.size)
        elif args.ref:
            rbox = square(args.ref, args.ref_size, ref.size)
        else:
            rbox = (0, 0, ref.width, ref.height)
        marks = [] if args.no_marks or not args.ref else [tuple(args.ref)]
        left, scale = render(ref, rbox, marks, args.enhance)
        reference = {"name": "reference", "image": "reference", "box": [round(v, 1) for v in rbox], "scale": round(scale, 3)}
    if args.tgt_box or len(candidates) <= 1:             # one target region; any candidates are marked inside it
        if args.tgt_box:
            tbox = clamp_box(tuple(args.tgt_box), tgt.size)
        elif candidates:
            tbox = square(candidates[0], tgt_size, tgt.size)
        else:
            tbox = (0, 0, tgt.width, tgt.height)
        numbered = len(candidates) > 1
        marks = [] if args.no_marks else [(x, y, CYAN, str(i + 1) if numbered else None) for i, (x, y) in enumerate(candidates)]
        regions = [("target", tbox, marks, OUT_SIDE)]
    else:                                                 # one square per candidate, in a 2 x 2 grid beside A
        cell = (OUT_SIDE - MARGIN - 12) // 2
        regions = [(f"candidate {i + 1}", square(c, tgt_size, tgt.size), [] if args.no_marks else [c], cell)
                   for i, c in enumerate(candidates)]
    rendered = []
    for name, box, marks, side in regions:
        canvas, scale = render(tgt, box, marks, args.enhance, side=side)
        rendered.append((name, box, canvas, scale))
    gap, strip = 12, 18
    width_cell = max(c.width for _, _, c, _ in rendered)
    height_cell = max(c.height for _, _, c, _ in rendered)
    columns = 1 if len(rendered) == 1 else 2
    rows_n = math.ceil(len(rendered) / columns)
    out = Image.new("RGB", (left.width + gap + columns * width_cell + (columns - 1) * gap,
                            max(strip + left.height, rows_n * (strip + height_cell) + (rows_n - 1) * gap)), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    out.paste(left, (0, strip))
    draw.text((MARGIN, 3), reference["name"], fill=(0, 0, 0), font=font)
    reference["at"] = [MARGIN, strip + MARGIN]
    panels = [reference]
    for i, (name, box, canvas, scale) in enumerate(rendered):
        x = left.width + gap + (i % columns) * (width_cell + gap)
        y = (i // columns) * (strip + height_cell + gap)
        out.paste(canvas, (x, y + strip))
        draw.text((x + MARGIN, y + 3), name, fill=(0, 0, 0), font=font)
        panels.append({"name": name, "image": "target", "box": [round(v, 1) for v in box], "scale": round(scale, 3),
                       "at": [x + MARGIN, y + strip + MARGIN]})
    path = save(out, "pair")
    print(json.dumps({"view": path, "panels": panels, **extra,
                      "note": "each panel's grid is in its own image's native pixels; scale is its magnification"}))


# --- geometry------------------------------------------------------------------------------------------------------

def solve(rows, rhs):
    """Least squares by the normal equations and Gauss-Jordan elimination (no numpy)."""
    n = len(rows[0])
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    atb = [sum(r[i] * v for r, v in zip(rows, rhs)) for i in range(n)]
    m = [ata[i] + [atb[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            sys.exit("the landmarks are degenerate (collinear or repeated); choose spread-out pairs")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [a - f * b for a, b in zip(m[r], m[col])]
    return [m[i][n] / m[i][i] for i in range(n)]


def cmd_fit(args):
    require_stage3("fit")
    pairs = [tuple(p) for p in args.pair]
    if args.model == "affine":
        if len(pairs) < 3:
            sys.exit("affine needs at least 3 pairs")
        rows, rhs = [], []
        for rx, ry, tx, ty in pairs:
            rows += [[rx, ry, 1, 0, 0, 0], [0, 0, 0, rx, ry, 1]]
            rhs += [tx, ty]
        a, b, c, d, e, f = solve(rows, rhs)
        mapping = lambda x, y: (a * x + b * y + c, d * x + e * y + f)
    else:
        if len(pairs) < 4:
            sys.exit("homography needs at least 4 pairs")
        rows, rhs = [], []
        for rx, ry, tx, ty in pairs:
            rows += [[rx, ry, 1, 0, 0, 0, -rx * tx, -ry * tx], [0, 0, 0, rx, ry, 1, -rx * ty, -ry * ty]]
            rhs += [tx, ty]
        h = solve(rows, rhs) + [1.0]
        mapping = lambda x, y: ((h[0] * x + h[1] * y + h[2]) / (h[6] * x + h[7] * y + 1),
                                (h[3] * x + h[4] * y + h[5]) / (h[6] * x + h[7] * y + 1))
    residuals = []
    for rx, ry, tx, ty in pairs:
        px, py = mapping(rx, ry)
        residuals.append(round(math.hypot(px - tx, py - ty), 2))
    ux, uy = mapping(*args.point)
    tgt = load("target")
    xs = [p[2] for p in pairs] + [ux]
    ys = [p[3] for p in pairs] + [uy]
    pad = 40
    box = clamp_box((min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad), tgt.size)
    marks = [(p[2], p[3], ORANGE) for p in pairs] + [(ux, uy, CYAN)]
    canvas, _ = render(tgt, box, marks)
    path = save(canvas, "fit", optional=True)
    print(json.dumps({"view": path, "model": args.model, "predicted": [round(ux, 1), round(uy, 1)],
                      "landmark_residuals_px": residuals,
                      "note": "orange: your target landmarks; cyan: where the reference point maps. Large residuals "
                              "mean the landmarks do not move together; the mapping is only as good as they are.",
                      **({"view_omitted": "view budget exhausted"} if path is None else {})}))


# --- matching------------------------------------------------------------------------------------------------------

def cmd_match(args):
    require_stage3("match")
    try:
        import cv2
        import numpy as np
    except ImportError:
        sys.exit("match needs OpenCV, which this sandbox does not have")
    ref = np.array(load("reference"))
    tgt = np.array(load("target"))
    x0, y0, x1, y1 = [int(v) for v in clamp_box(tuple(args.search), (tgt.shape[1], tgt.shape[0]))]
    region = tgt[y0:y1, x0:x1]
    half = int(args.size // 2)
    rx, ry = int(round(args.ref[0])), int(round(args.ref[1]))
    patch = ref[max(0, ry - half):ry + half, max(0, rx - half):rx + half]
    if half < 1 or min(patch.shape[:2]) < 2:
        sys.exit("reference patch is empty or too small; check --ref and --size")
    offset = (rx - max(0, rx - half), ry - max(0, ry - half))
    r, g, b = patch[..., 0].astype(int), patch[..., 1].astype(int), patch[..., 2].astype(int)
    mask = (~((r > 170) & (g < 90) & (b < 90) & (r - np.maximum(g, b) > 110))).astype(np.uint8) * 255
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))           # also drop the marker's anti-aliased edge
    candidates = []
    if args.method == "template":
        visible = patch[mask != 0]
        if not visible.size or not np.any(visible):
            sys.exit("reference patch has no unmasked image signal; choose a larger --size")
        if np.all(np.ptp(visible, axis=0) == 0):
            sys.exit("reference patch has no unmasked texture; choose a larger --size")
        signal = np.any(region != 0, axis=2).astype(np.float32)
        for s in (0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 2.0):
            p = cv2.resize(patch, None, fx=s, fy=s)
            m = cv2.resize(mask, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_NEAREST)
            if p.shape[0] >= region.shape[0] or p.shape[1] >= region.shape[1] or p.shape[0] < 8:
                continue
            if not np.any(p[m != 0]):
                continue
            score = cv2.matchTemplate(region, p, cv2.TM_CCORR_NORMED, mask=m)
            # Masked normalized correlation is undefined at zero-energy locations. OpenCV can return NaN, infinity
            # or roundoff there; never promote those into proposals. The binary count has an exact zero threshold.
            count = cv2.matchTemplate(signal, (m != 0).astype(np.float32), cv2.TM_CCORR)
            valid = np.isfinite(score) & (score > 0) & (score <= 1.0001) & (count > 0.5)
            score = np.where(valid, np.minimum(score, 1.0), -np.inf)
            for _ in range(3):
                _, best, _, (bx, by) = cv2.minMaxLoc(score)
                if not math.isfinite(best):
                    break
                candidates.append({"x": round(x0 + bx + offset[0] * s, 1), "y": round(y0 + by + offset[1] * s, 1),
                                   "score": round(float(best), 4), "scale": s})
                cv2.rectangle(score, (bx - p.shape[1] // 2, by - p.shape[0] // 2),
                              (bx + p.shape[1] // 2, by + p.shape[0] // 2), -math.inf, -1)
        candidates.sort(key=lambda c: -c["score"])
        keep = []
        for c in candidates:
            if all(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) > args.size / 4 for k in keep):
                keep.append(c)
        candidates = keep[:5]
    else:
        sift = cv2.SIFT_create()
        k1, d1 = sift.detectAndCompute(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), mask)
        k2, d2 = sift.detectAndCompute(cv2.cvtColor(region, cv2.COLOR_RGB2GRAY), None)
        if d1 is None or d2 is None or len(k1) < 3 or len(k2) < 3:
            sys.exit("too few SIFT features; try a larger --size or the template method")
        good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
        if len(good) < 3:
            sys.exit(f"only {len(good)} distinctive SIFT matches; try the template method")
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if affine is None:
            sys.exit("no consistent SIFT transform; try the template method")
        px, py = affine @ np.array([offset[0], offset[1], 1.0])
        candidates = [{"x": round(x0 + px, 1), "y": round(y0 + py, 1), "matches": len(good),
                       "inliers": int(inliers.sum()), "scale": round(float(np.hypot(*affine[0, :2])), 3)}]
    if not candidates:
        sys.exit("no candidates; check --search and --size")
    pil = Image.fromarray(tgt)
    canvas, _ = render(pil, (x0, y0, x1, y1), [(c["x"], c["y"], ORANGE if i else CYAN) for i, c in enumerate(candidates)])
    path = save(canvas, "match", optional=True)
    print(json.dumps({"view": path, "method": args.method, "candidates": candidates,
                      "note": "candidates come from appearance alone: verify them (cyan is the best) before answering",
                      **({"view_omitted": "view budget exhausted"} if path is None else {})}))


# --- staged workflow ------------------------------------------------------------------------------------------------

def keystream(n):
    """The key the harness sealed the candidates with: derived from the target image's bytes."""
    with open(find("target"), "rb") as f:
        key = hashlib.sha256(f.read()).digest()
    return b"".join(hashlib.sha256(key + i.to_bytes(4, "big")).digest() for i in range(n // 32 + 1))[:n]


def unseal(blob):
    data = base64.b64decode(blob)
    return json.loads(bytes(a ^ b for a, b in zip(data, keystream(len(data)))))


def named_surface():
    """With reference_first, the surface named in stage 1 (what A's exact centre is on), or None."""
    path = os.path.join(STATE, "surface.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["surface"]


def keep_surface_note():
    surface = named_surface()
    if surface is None:
        return ""
    return (f" You said A is on: {surface}. A stays on that surface: if it is not visible at A's place in IMAGE 2 "
            f"(it left the image, or something covers it), answer occluded; never move A to a neighbouring surface "
            f"because that one is visible.")


def cmd_surface(args):
    """reference_first: name the surface at A's exact centre; required before commit, and repeated after it."""
    if not (STAGES and STAGES.get("reference_first")):
        sys.exit("surface belongs to the staged workflow with reference_first; this session has none")
    if committed() is not None:
        sys.exit(f"stage 1 is over; you said A is on: {named_surface()}")
    text = " ".join(args.text).strip()
    if len(text) < 3:
        sys.exit('name the surface in a few words: python3 zoom.py surface "..."')
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "surface.json"), "w") as f:
        json.dump({"surface": text}, f)
    print(json.dumps({"surface": text, "note": "Now look for this surface in IMAGE 2 with overviews, then commit."}))


def cmd_commit(args):
    """End stage 1 with a coarse point in the target (or occluded); once per session."""
    if not STAGES:
        sys.exit("commit belongs to the staged workflow; this session has no stages")
    if committed() is not None:
        sys.exit(f"already committed: {json.dumps(committed())}")
    if STAGES.get("reference_first") and named_surface() is None:
        sys.exit('first name the surface at A\'s exact centre: python3 zoom.py surface "..." (look at A closely first: '
                 'python3 zoom.py view reference --center X Y --size 60)')
    tgt = load("target")
    if args.point == ["occluded"]:
        answer = {"occluded": True, "x": None, "y": None}
    else:
        try:
            x, y = (float(v) for v in args.point)
        except ValueError:
            sys.exit("commit X Y (native target pixels) or commit occluded")
        if not (0 <= x < tgt.width and 0 <= y < tgt.height):
            sys.exit(f"the point must lie inside the target (0 <= x < {tgt.width}, 0 <= y < {tgt.height})")
        answer = {"occluded": False, "x": round(x, 1), "y": round(y, 1)}
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "commit.json"), "w") as f:
        json.dump({**answer, "views_before": views_made()}, f)
    if not with_candidates():                             # the staged workflow without candidates
        print(json.dumps({"committed": answer, "note": (
            "Stage 2 now: look closer where A should be; if you see A's own surface, answer its position, otherwise "
            "answer occluded." if answer["occluded"] else "Stage 2 now: check, then answer.") + keep_surface_note()}))
        return
    if answer["occluded"]:
        print(json.dumps({"committed": answer, "candidates": None,
                          "note": "No candidates: the matchers only place a point you judge visible. Stage 3 now: look "
                                  "closer where A should be; if you see A's own surface, answer its position, "
                                  "otherwise answer occluded." + keep_surface_note()}))
        return
    show_candidates(committed(), tgt)


def show_candidates(done, tgt):
    """Stage 2, printed by commit X Y: where RoMa v2 and AllTracker (two frames) put A, beside the first answer, in one
    target view (the stage's one view, apart from both budgets). Positions only: a matcher appears where it has A
    visible inside IMAGE 2, and its visibility call is never shown, since the agent judges visibility."""
    found = unseal(STAGES["sealed"])
    you = (done["x"], done["y"])
    rows, marks = {}, [(you[0], you[1], YELLOW, "1 you")]
    for number, (name, color) in enumerate((("romav2", CYAN), ("alltracker", MAGENTA)), 2):
        c = found.get(name) or {}
        if c.get("x") is None or c.get("occluded") or not (0 <= c["x"] < tgt.width and 0 <= c["y"] < tgt.height):
            rows[name] = "not shown"
            continue
        rows[name] = {"point": [round(c["x"], 1), round(c["y"], 1)],
                      "px_from_you": round(math.hypot(c["x"] - you[0], c["y"] - you[1]), 1)}
        marks.append((c["x"], c["y"], color, f"{number} {'RoMa' if name == 'romav2' else 'AllTracker'}"))
    xs, ys = [m[0] for m in marks], [m[1] for m in marks]
    side = max(max(xs) - min(xs) + 120, max(ys) - min(ys) + 120, max(tgt.width, tgt.height) / 4)
    box = square(((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2), side, tgt.size)
    canvas, _ = render(tgt, box, marks)
    path = save(canvas, "candidates", kind="candidates")
    with open(os.path.join(STATE, "commit.json"), "w") as f:
        json.dump({**done, "candidate_views": 1}, f)
    both = [rows[n]["point"] for n in ("romav2", "alltracker") if isinstance(rows[n], dict)]
    out = {"committed": {k: done[k] for k in ("occluded", "x", "y")}, "view": path, "box": [round(v, 1) for v in box],
           "you": list(you), **rows}
    if len(both) == 2:
        out["romav2_to_alltracker_px"] = round(math.hypot(both[0][0] - both[1][0], both[0][1] - both[1][1]), 1)
    alltracker = ("AllTracker, run through every frame from the reference to IMAGE 2, is precise while it holds the "
                  "point, on moving objects too, but can jump to another thing after an occlusion or a fast motion"
                  if STAGES.get("alltracker_video") else
                  "AllTracker is better on moving or deforming objects but often off")
    out["note"] = ("yellow 1 = your first answer, cyan 2 = RoMa v2, magenta 3 = AllTracker, each shown only where the "
                   "matcher is confident of its point. RoMa v2 is very accurate on the static scene and usually wrong "
                   f"on objects that moved; {alltracker}; when the "
                   "two agree they are usually right. They place A; whether A is visible is yours to judge from what "
                   "you see. Stage 3 now: check, then answer." + keep_surface_note())
    print(json.dumps(out))


def main():
    doc = __doc__ if with_candidates() or not STAGES else __doc__.replace(   # no candidates: no stage 2 to describe
        "your first answer; it ends stage 1 and shows, in one\n                                        # view, where two "
        "automatic matchers put A (stage 2)\nand stage 3", "your first answer; it ends stage 1\nand stage 2")
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="the two images and their sizes")
    sub.add_parser("marks", help="red marks in the reference with exact centres")
    sub.add_parser("frames", help="optional temporal inspection: list available intermediate frame indices")
    frame = sub.add_parser("frame", help="optional temporal inspection: one intermediate frame or region")
    frame.add_argument("index", type=int, help="an available native video frame index, as listed by frames")
    frame_region = frame.add_mutually_exclusive_group()
    frame_region.add_argument("--center", nargs=2, type=float, metavar=("X", "Y"))
    frame_region.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    frame.add_argument("--size", type=float, help="side of the square region, native pixels (default: 200)")
    frame.add_argument("--mark", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    frame.add_argument("--enhance", choices=["auto", "bright", "gamma", "edges", "gray"])
    view = sub.add_parser("view", help="a region of one image, with a native-coordinate grid")
    view.add_argument("image", choices=["reference", "target"])
    view.add_argument("--center", nargs=2, type=float, metavar=("X", "Y"))
    view.add_argument("--size", type=float, default=200, help="side of the square region, native pixels")
    view.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    view.add_argument("--mark", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    view.add_argument("--enhance", choices=["auto", "bright", "gamma", "edges", "gray"])
    for name, helptext in (("compare", "same-scale crops of reference and target, side by side"),
                           ("overlay", "the two crops blended and as a checkerboard")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--ref", nargs=2, type=float, required=True, metavar=("X", "Y"))
        p.add_argument("--tgt", nargs=2, type=float, required=True, metavar=("X", "Y"))
        p.add_argument("--size", type=float, default=96, help="side of both regions, native pixels")
        if name == "compare":
            p.add_argument("--no-marks", action="store_true")
            p.add_argument("--enhance", choices=["auto", "bright", "gamma", "edges", "gray"])
    pair = sub.add_parser("pair", help="reference and target in one view, each side zoomed on its own")
    pair.add_argument("--ref", nargs=2, type=float, metavar=("X", "Y"), help="reference point at the centre of its side")
    pair.add_argument("--ref-size", type=float, default=160, help="side of the reference square, native pixels")
    pair.add_argument("--ref-box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    pair.add_argument("--tgt", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"),
                      help="a target point or candidate; up to 4")
    pair.add_argument("--tgt-size", type=float, help="side of each target square (default: --ref-size)")
    pair.add_argument("--tgt-box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    pair.add_argument("--align", nargs=4, type=float, action="append", default=[], metavar=("RX", "RY", "TX", "TY"),
                      help="a landmark pair; 2+ resample the reference side to the target's scale and orientation")
    pair.add_argument("--enhance", choices=["auto", "bright", "gamma", "edges", "gray"])
    pair.add_argument("--no-marks", action="store_true")
    fit = sub.add_parser("fit", help="map the reference point through a transform fitted to your landmark pairs")
    fit.add_argument("--pair", nargs=4, type=float, action="append", required=True,
                     metavar=("RX", "RY", "TX", "TY"), help="a landmark in the reference and the same one in the target")
    fit.add_argument("--point", nargs=2, type=float, required=True, metavar=("X", "Y"), help="reference point to map")
    fit.add_argument("--model", choices=["affine", "homography"], default="affine")
    match = sub.add_parser("match", help="appearance matching of the reference patch in a target region")
    match.add_argument("--ref", nargs=2, type=float, required=True, metavar=("X", "Y"))
    match.add_argument("--size", type=float, default=48, help="side of the reference patch")
    match.add_argument("--search", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    match.add_argument("--method", choices=["template", "sift"], default="template")
    surface = sub.add_parser("surface", help="reference_first: the surface at A's exact centre, before commit")
    surface.add_argument("text", nargs="+", help="a few words, e.g. \"the trees behind the rider\"")
    commit = sub.add_parser("commit", help="staged workflow: your first answer (X Y, or occluded)"
                            + ("; shows the candidates" if with_candidates() or not STAGES else ""))
    commit.add_argument("point", nargs="+", help="X Y in native target pixels, or the word occluded")
    check = sub.add_parser("check", help="compare and overlay of a candidate against A, in one view")
    check.add_argument("--ref", nargs=2, type=float, required=True, metavar=("X", "Y"))
    check.add_argument("--tgt", nargs=2, type=float, required=True, metavar=("X", "Y"))
    check.add_argument("--size", type=float, default=64, help="side of both regions, native pixels")
    check.add_argument("--enhance", choices=["auto", "bright", "gamma", "edges", "gray"])
    args = parser.parse_args()
    globals()["cmd_" + args.command](args)


if __name__ == "__main__":
    main()
