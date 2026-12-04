"""One agent session's workspace: the two images, the image tool `zoom.py`, the optional archive of intermediate
frames, and the prompt.

The tool texts and the prompt template are the paper's: a run builds byte for byte the prompt and the tool its
sessions had. The staged workflow has three stages with the expert candidates (the AgenTAP protocol) and two without
them (Agentic with tools). With the full video, the AllTracker candidate is its full-video run and the agent may open
the frames between the reference and the target.
"""
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent / "harness"
EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png"}
STAGE_DEFAULTS = {"coarse_views": 2, "refine_views": 5, "min_fraction": 0.3333}   # the paper's budgets
ARCHIVE = "temporal_frames.zip"

STAGED_TOOL_TEXT = """Stage 1, a first answer (at most {coarse_views} views, overviews only): is A visible in IMAGE 2, and if so roughly where?

    python3 zoom.py marks                                        # red marks in the reference with exact centres (find A)
    python3 zoom.py view reference|target --box X0 Y0 X1 Y1      # a region showing at least a third of the image each way
    python3 zoom.py view reference|target --center X Y --size S [--mark X Y]   # the same, as a square; --mark draws a point
    python3 zoom.py commit X Y                                   # visible, roughly here; this ends stage 1
    python3 zoom.py commit occluded                              # not visible: hidden, outside IMAGE 2, or turned away

Stage 2, the candidates (after commit X Y only; one view, shown by commit): where two automatic matchers put A, from
the same two frames, drawn beside your first answer; a matcher appears only where it is confident of its point.
    RoMa v2 (dense image matcher): very accurate on the static scene, usually wrong on objects that moved.
    AllTracker (point tracker, given the two frames): better on moving or deforming objects, but often off.
    When the two agree they are usually right. They place A; whether A is visible is yours to judge.
After commit occluded there are no candidates: go on to stage 3 and look closer.

Stage 3, check and answer (at most {refine_views} views; every command, close zooms included):

    python3 zoom.py check --ref X Y --tgt X Y --size 64          # A and a candidate side by side, and blended/checkered
    python3 zoom.py view target --center X Y --size 80 --mark X Y        # zoom in; a cyan crosshair at X, Y
    python3 zoom.py view target --center X Y --size 120 --enhance auto   # brighter / more contrast (also bright, gamma, edges, gray)
    python3 zoom.py fit --pair RX RY TX TY --pair ... --point X Y [--model affine|homography]
        # map the reference point through a transform fitted to landmark pairs you are sure of
    python3 zoom.py match --ref X Y --size 48 --search X0 Y0 X1 Y1 [--method template|sift]
        # appearance matching of the patch around A in a target region; proposals only

Then answer: a point (yours, a candidate or a refined one) or occluded. Change whether A is visible from your first
answer only for what you see yourself in a view."""
# Without `candidates` in the model config, the same workflow with nothing between the first answer and the close
# checks (the ablation of the candidates): two stages, the second one stage 3's commands and budget.
STAGED_NOCAND_TOOL_TEXT = (STAGED_TOOL_TEXT[:STAGED_TOOL_TEXT.index("Stage 2, the candidates")]
                           + STAGED_TOOL_TEXT[STAGED_TOOL_TEXT.index("Stage 3, check and answer"):]
                           .replace("Stage 3, check and answer", "Stage 2, check and answer")
                           .replace("# A and a candidate side by side", "# A and a point side by side")
                           .replace("a point (yours, a candidate or a refined one)", "a point (yours or a refined one)"))
# `stages: {alltracker_video: true}`: the model config's AllTracker candidates are its full-video run (every frame
# from the reference to the target, at high resolution), and stage 2's wording says so. RoMa v2 stays two-frame.
# Without the key the staged prompt and zoom.py are unchanged.
ALLTRACKER_VIDEO_TEXT = (
    ("where two automatic matchers put A, from\nthe same two frames, drawn",
     "where two automatic matchers put A, RoMa v2\nfrom the two frames and AllTracker from the whole video, drawn"),
    ("    AllTracker (point tracker, given the two frames): better on moving or deforming objects, but often off.",
     "    AllTracker (point tracker, run through every frame from the reference to IMAGE 2 at high resolution): precise\n"
     "    while it holds the point, on moving objects too, but after an occlusion or a fast motion it can jump to another thing."))

# What each agent's prompt says about opening views, its own tools and the answer.
AGENT_VALUES = {
    "codex": {"open_views": "Make a view with the tool, then open the file it prints with the `view_image` tool.",
              "own_tools": "All of your own vision tools are allowed too: `view_image` opens any image here, and with "
                           "detail \"original\" it shows the file at its full resolution instead of resized (useful for "
                           "`{reference_file}` and `{target_file}` themselves).",
              "answer": "Your final message is the answer only: JSON in the schema below, with x and y in native "
                        "target-image pixels."},
    "claude_code": {"open_views": "Make a view with the tool through Bash, then open the file it prints with your Read tool, "
                                  "which shows images.",
                    "own_tools": "Read also opens `{reference_file}` and `{target_file}` themselves.",
                    "answer": "Give your answer through the structured output: x and y in native target-image pixels."},
}

TEMPORAL_LINE = ("\n- `temporal_frames.zip`: unmarked intermediate frames from this request's video, "
                 "queried through zoom.py. They carry no point annotations.")
TEMPORAL_TOOLS = """

Optional temporal inspection:
    python3 zoom.py frames                               # available frame indices and endpoint indices; no view
    python3 zoom.py frame INDEX                          # inspect an intermediate frame with its own pixel grid
    python3 zoom.py frame INDEX --center X Y --size 160   # inspect a local region in that intermediate frame
    python3 zoom.py frame INDEX --box X0 Y0 X1 Y1 --enhance auto

Choose whether and when to inspect intermediate frames to resolve uncertainty about identity, orientation,
or visibility. Every rendered temporal view uses the same view budget as a spatial view. Frame coordinates
belong to the displayed frame; return the final coordinate and visibility in IMAGE 2 only."""
TEMPORAL_STAGED = ("\nTemporal image inspection belongs to Stage 3, after commit, and uses its refinement budget. "
                   "Form the Stage 1 hypothesis from the two endpoint images alone.")
TEMPORAL_TEMPLATE = (
    ("holds exactly two images and {tool_count}:",
     "holds two endpoint images, an archive of intermediate frames, and {tool_count}:"),
    ("There is nothing else to use: no internet, no other files, no dataset. "
     "Both images are attached to this message; look at them first.",
     "There is no internet or access to the source dataset. Both endpoint images are attached "
     "to this message; look at them first. Use zoom.py for optional intermediate-frame inspection."),
    ("so every view is a comparison.",
     "for endpoint comparisons; temporal views inspect individual intermediate frames."),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def prompt_for(task, reference_file, target_file, size, agent, candidates, video, max_views=8, stages=None):
    """The agent's prompt: the staged template with the tool text of the protocol, and the task appended unchanged."""
    views = int(max_views)
    budget = f"Render at most {views} views with zoom.py in total, then answer." if views else \
        "There is no fixed limit on views, but answer as soon as you are sure."
    values = {**AGENT_VALUES[agent], "reference_file": reference_file, "target_file": target_file,
              "target_width": size[0], "target_height": size[1], "budget": budget,
              "tool_count": "one tool", "more_tools": ""}
    stages = {**STAGE_DEFAULTS, **(stages or {})}
    values["tools"] = STAGED_TOOL_TEXT if candidates else STAGED_NOCAND_TOOL_TEXT
    values.update(coarse_views=stages["coarse_views"], refine_views=stages["refine_views"],
                  stage_count="three" if candidates else "two")
    if video and candidates:                              # the AllTracker candidate is its full-video run
        for old, new in ALLTRACKER_VIDEO_TEXT:
            values["tools"] = values["tools"].replace(old, new)
    template = (HERE / "prompt_staged.md").read_text()
    if video:
        values["more_tools"] += TEMPORAL_LINE
        values["tools"] += TEMPORAL_TOOLS + TEMPORAL_STAGED
        for old, new in TEMPORAL_TEMPLATE:
            template = template.replace(old, new)
    for key, value in values.items():                     # not str.format: the task's JSON example has braces
        template = template.replace("{" + key + "}", str(value))
    return template.replace("{task}", task)               # last, so placeholders inside the task stay as they are


def tool_for(max_views, files, stages=None, temporal=None, source=None):
    """zoom.py with its view budget, the endpoint file names, the stages (with the sealed candidates) and the temporal
    frame list written in."""
    text = (source or HERE / "zoom.py").read_text()
    for name, value in (("MAX_VIEWS", str(int(max_views))), ("FILES", json.dumps(files)),
                        *((("STAGES", json.dumps(stages)),) if stages else ()),
                        *((("TEMPORAL", json.dumps(temporal)),) if temporal else ())):
        text, count = re.subn(rf"^{name} = .*$", f"{name} = {value}", text, count=1, flags=re.M)
        if count != 1:
            raise RuntimeError(f"zoom.py lost its {name} line")
    return text


def seal(points, target_bytes):
    """The candidates as zoom.py's `commit` opens them: XOR with a key from the target image's bytes, so that an agent
    reading zoom.py sees an opaque string."""
    data = json.dumps(points, sort_keys=True).encode()
    key = hashlib.sha256(target_bytes).digest()
    stream = b"".join(hashlib.sha256(key + i.to_bytes(4, "big")).digest() for i in range(len(data) // 32 + 1))
    return base64.b64encode(bytes(a ^ b for a, b in zip(data, stream))).decode()


def temporal_archive(clip_zip, reference_frame, target_frame, out):
    """The frames strictly between the two endpoints, from the dataset's per-clip archive, as the session's
    temporal_frames.zip; returns zoom.py's context for them."""
    members = []
    with zipfile.ZipFile(clip_zip) as source:
        names = {int(re.match(r"f(\d+)\.", n).group(1)): n for n in source.namelist()}
        with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_STORED) as archive:
            for index in range(reference_frame + 1, target_frame):
                name = names[index]
                member = f"frames/{index:09d}{Path(name).suffix}"
                info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o100444 << 16
                archive.writestr(info, source.read(name))
                members.append((index, member))
    return {"archive": ARCHIVE, "reference_frame": reference_frame, "target_frame": target_frame,
            "frames": {str(index): member for index, member in members}}


def build(work, query, task, agent, candidates=None, video_zip=None, max_views=8, stages=None, zoom_source=None):
    """Write one session's workspace into `work` and return (file names, prompt, receipt).

    `candidates` is {source: {x, y, occluded, visibility}} for the AgenTAP protocol, or None for Agentic with tools.
    `video_zip` is the query's clip archive for the full-video protocol, or None for two images."""
    from PIL import Image
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    images = [Path(query["reference_image"]).read_bytes(), Path(query["target_image"]).read_bytes()]
    names, receipt = [], {}
    for stem, data in zip(("reference", "target"), images):
        mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
        name = stem + EXTENSIONS[mime]
        (work / name).write_bytes(data)
        names.append(name)
        receipt[stem] = {"file": name, "bytes": len(data), "sha256": sha256(data)}
    size = Image.open(io.BytesIO(images[1])).size
    context = None
    if video_zip is not None:
        context = temporal_archive(video_zip, query["reference_frame"], query["target_frame"], work / ARCHIVE)
        context = {**{k: context[k] for k in ("archive", "reference_frame", "target_frame")},
                   "width": size[0], "height": size[1], "frames": context["frames"]}
        receipt["temporal"] = {"archive": ARCHIVE, "frames": len(context["frames"]),
                               "sha256": sha256((work / ARCHIVE).read_bytes())}
    tool_stages = {**STAGE_DEFAULTS, **(stages or {})}
    if video_zip is not None and candidates is not None:
        tool_stages["alltracker_video"] = True
    if candidates is not None:
        tool_stages["sealed"] = seal(candidates, images[1])
        receipt["candidates"] = candidates
    tool_stages = {k: int(v) if isinstance(v, bool) else v for k, v in tool_stages.items()}
    tool = tool_for(max_views, {"reference": names[0], "target": names[1]}, tool_stages, context, zoom_source)
    (work / "zoom.py").write_text(tool)
    receipt["zoom_sha256"] = sha256(tool.encode())
    prompt = prompt_for(task, names[0], names[1], size, agent, candidates is not None, video_zip is not None,
                        max_views, stages)
    receipt["prompt_sha256"] = sha256(prompt.encode())
    return names, prompt, receipt
