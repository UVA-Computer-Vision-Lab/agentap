"""The Apptainer container every agent session runs in, shared by Codex and Claude Code.

`apptainer exec --userns --net --network none --containall --pid --writable-tmpfs --no-home --cleanenv`: no
network, no capabilities, no-new-privileges (inside.py checks all three before it starts anything), the launcher's
environment not passed on. Mounted: the workspace (the query's two images, zoom.py and, for the full video, the archive of
intermediate frames: these read-only), inside.py (read-only), the session's broker socket directory (read-only: connecting needs no write access, replacing
the socket would), and what the agent adds (its CLI, read-only). The image (agent-tracker.def) has Python 3.11 with
Pillow, NumPy and OpenCV for zoom.py. The agent's model calls go to 127.0.0.1:18080, which inside.py relays to the
host broker (broker.py) that holds the API key.
"""
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
WORK, BROKER_DIR, MODEL_PORT = "/opt/work", "/run/broker", 18080
SCHEMA = "/opt/harness/schema.json"             # the answer schema, mounted read-only (Codex's --output-schema)
IMAGE = Path(os.environ.get("AGENTAP_IMAGE") or HERE / "agent-tracker.sif")


def host_environment():
    """The launcher's environment without the variables Apptainer would carry into the container."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("APPTAINER", "SINGULARITY"))}


def apptainer_command(workspace, image, socket_dir, mounts, environment, command, protected=()):
    """argv for: apptainer exec [isolation] [mounts] image python3 inside.py --socket ... -- <command>.

    mounts: (host path, container path) pairs, mounted read-only. environment: variables for the command; HOME is
    passed as HARNESS_HOME (Apptainer will not take HOME from --env) and set by inside.py."""
    if not shutil.which("apptainer"):
        raise FileNotFoundError("apptainer is required (on a cluster, often `module load apptainer`)")
    if not Path(image).is_file():
        raise FileNotFoundError(f"no image {image}; build it with `bash agentap/harness/build_sif.sh`")
    argv = ["apptainer", "exec", "--userns", "--net", "--network", "none", "--containall", "--pid",
            "--writable-tmpfs", "--no-home", "--cleanenv", "--pwd", WORK,
            "--bind", f"{workspace}:{WORK}",
            "--bind", f"{HERE / 'inside.py'}:/opt/harness/inside.py:ro",
            "--bind", f"{HERE / 'schema.json'}:{SCHEMA}:ro",
            "--bind", f"{socket_dir}:{BROKER_DIR}:ro"]
    for host, inside in mounts:
        argv += ["--bind", f"{host}:{inside}:ro"]
    for name in protected:
        argv += ["--bind", f"{Path(workspace) / name}:{WORK}/{name}:ro"]
    environment = dict(environment)
    if "HOME" in environment:
        environment["HARNESS_HOME"] = environment.pop("HOME")
    for key, value in environment.items():
        argv += ["--env", f"{key}={value}"]
    return argv + [str(image), "python3", "/opt/harness/inside.py", "--socket", f"{BROKER_DIR}/model.sock",
                   "--port", str(MODEL_PORT), "--", *command]
