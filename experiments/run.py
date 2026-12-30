"""Inspect or execute one registered drive, recording job or distillation run."""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONF = ROOT / "configs"
CODE = HERE / "cluster_hugsim"
CLIENTS = CODE / "clients"
WORK = Path(os.environ.get("FOGSPEED_HOME", ROOT / "work")).expanduser().resolve()
LIB = WORK / "third_party"
SIM = LIB / "HUGSIM"
ARGS = SIM / "configs/sim"
DATA = WORK / "data"
WEIGHTS = WORK / "weights"
OUT = WORK / "outputs"
APY = os.environ.get("FOGSPEED_ALPAMAYO", "python")
UPY = os.environ.get("FOGSPEED_UNIAD", "python")
LPY = os.environ.get("FOGSPEED_LTF", sys.executable)
ALP = os.environ.get("FOGSPEED_CHECKPOINT", "nvidia/Alpamayo-1.5-10B")
LTF = WEIGHTS / "ltf_seed_0_state.pth"
UNI = WEIGHTS / "uniad_base_e2e.pth"


def read(name):
    return json.loads((CONF / (name + ".json")).read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def options(items):
    return [s for key, value in items.items() for s in ("--" + key, str(value))]


def dataset(street):
    if street.startswith("scene-"):
        return "nuscenes"
    if street.isdigit() and len(street) == 3:
        return "pandaset"
    if street.startswith("0000_"):
        return "kitti360"
    if street.endswith("_0_200"):
        return "waymo"
    raise ValueError(street)


def planner(spec, requests):
    name = spec["client"]
    if name == "drivor":
        repository = "DrivoR"
        py = os.environ.get("FOGSPEED_NAV", sys.executable)
        params = {"policy": name, "navsim": LIB / repository, "weights": WEIGHTS}
        return {
            "command": [py, "-Bu", str(CLIENTS / "nav_client.py"), *options(params)],
            "cwd": str(SIM),
            "overlay": os.environ.get("FOGSPEED_NAV_OVERLAY", ""),
        }
    if name.startswith("alpamayo"):
        return {"request": requests[spec["request"]]}
    recording = spec.get("record")
    ft = spec.get("distilled")
    if name.startswith("ltf"):
        state = OUT / "train_ltf/ltf_dl3_ft.pth" if ft else LTF
        program = {"ltf": "ltf_client", "ltf_ft": "ltf_client_sym", "ltf_rec": "ltf_client_rec"}[name]
        args = {"navsim": LIB / "NAVSIM", "state": state, "replan-every": 5}
        if name == "ltf_ft":
            args["sym"] = 0
        if recording:
            args["rec-every"] = 2
        else:
            args.update(probes="", drive="none")
        job = {"cwd": str(SIM), "overlay": os.environ.get("FOGSPEED_LTF_OVERLAY", "")}
        py = LPY
    else:
        state = OUT / "train_uniad/uniad_ud_ft.pth" if ft else UNI
        program = {
            "uniad": "uniad_client",
            "uniad_ft": "uniad_p13_client",
            "uniad_p47": "uniad_p47_client",
            "uniad_mem0": "uniad_mem0_client",
            "uniad_rec": "uniad_rec_client",
        }[name]
        args = {"ckpt": state, "replan-every": 5, "rgb-as-is": 0}
        if name == "uniad_mem0":
            args["mem0"] = int(spec["reset"])
        if name == "uniad_ft":
            args.update(gov="none", venv=0)
        args.update(spec.get("control", {}))
        job = {"cwd": str(LIB / "UniAD")}
        py = UPY
    if recording:
        args.update(perturb=recording["perturb"], seed=recording["seed"])
    job["command"] = [py, "-u", str(CLIENTS / (program + ".py")), *options(args)]
    return job


def drive(spec, scenario, requests, output):
    ds = dataset(scenario["scene_name"])
    models = DATA / "scenes_unz" / ds
    base = {
        "realcar_path": str(DATA / "3DRealCar"),
        "model_base": str(models),
        "output_dir": str(output),
        "HD_map": {"path": str(DATA / "nusc_map_cache"), "version": "nusc_trainval"},
    }
    args = dict(
        scenario=output / "scenario.json",
        base=output / "base.json",
        camera=ARGS / (ds + "_camera.yaml"),
        kinematic=ARGS / "kinematic.yaml",
        client=HERE / "dispatch.sh",
        out=output,
    )
    args.update({"ad-cuda": 0, "io-timeout": 400, "save-every": 10})
    args.update(spec["arguments"])
    job = {
        "output": str(output),
        "cwd": str(SIM),
        "command": [sys.executable, "-u", str(CODE / spec["driver"]), *options(args)],
        "files": {"scenario": scenario, "base": base, "client": planner(spec, requests)},
        "requires": [
            str(x)
            for x in (args["camera"], args["kinematic"], models / scenario["scene_name"] / "cfg.yaml")
        ],
    }
    if spec.get("server"):
        job["server"] = [
            APY,
            "-u",
            str(CLIENTS / spec["server"]),
            "--srv-dir",
            str(output / "server"),
            "--ckpt",
            ALP,
        ]
    return job


def evaluation():
    specs = read("setups")
    scenarios = read("scenarios")
    requests = read("requests")
    for row in csv_rows(CONF / "jobs.csv"):
        spec = specs[row["setup"]].copy()
        spec["arguments"] = dict(spec["arguments"], **{"fluct-seed": int(row["fluctuation_seed"])})
        yield row["id"], drive(spec, scenarios[row["scenario"]], requests, OUT / "drives" / row["id"])


def recordings():
    source = next(v for v in read("scenarios").values() if v["mode"] == "nolead_v10")
    for i, r in enumerate(csv_rows(CONF / "recordings.csv"), 1):
        pol = r["policy"]
        street = r["street"]
        scenario = dict(source, scene_name=street)
        name = f"{pol}_{street}_nl_clear_{r['setting']}"
        spec = {
            "driver": "cl_fog_p03.py",
            "client": pol + "_rec",
            "record": r,
            "arguments": {
                "dt": 0.1,
                "max-time": 12,
                "stop-hold": 2.0,
                "jpeg": 0,
                "v-cap": 0,
                "read-gov": r["speed"] if pol == "ltf" else 0,
            },
        }
        if pol == "uniad":
            spec["control"] = {"gov": "rgb", "venv": r["speed"]}
        yield str(i), drive(spec, scenario, {}, OUT / ("cl" + r["source"]) / name)


def training(policy):
    directory = OUT / ("train_" + policy)
    args = {"out": directory, "workers": 7, "seed": 0}
    if policy == "ltf":
        args.update(
            {
                "data": f"{OUT}/cldl3gen,{OUT}/cldl5gen",
                "navsim": LIB / "NAVSIM",
                "state": LTF,
                "bs": 8,
                "lr": 2e-5,
                "epochs": 6,
                "p-clear": 0.25,
            }
        )
        py, code, cwd = LPY, "train_dl5.py", SIM
    elif policy == "uniad":
        args.update(data=OUT / "cludgen", ckpt=UNI, lr=1e-5, epochs=3, accum=4)
        py, code, cwd = UPY, "train_ud.py", LIB / "UniAD"
    else:
        raise ValueError("Choose ltf or uniad")
    return {
        "output": str(directory),
        "cwd": str(cwd),
        "train": policy,
        "command": [py, "-u", str(CODE / code), *options(args)],
    }


@contextmanager
def service(job, output, env):
    if "server" not in job:
        yield
        return
    directory = output / "server"
    directory.mkdir()
    env["ALP_SRV"] = str(directory)
    with (output / "server.log").open("x") as log:
        process = subprocess.Popen(
            job["server"], cwd=job["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 1200
            while not (directory / "ready").is_file():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Server startup failed. See {log.name}")
                time.sleep(0.25)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@contextmanager
def steering_service(job, output, env):
    import tempfile

    env.pop("FOGSPEED_STEERING_SOCKET", None)
    env.pop("FOGSPEED_STEERING", None)
    if "steering" not in job:
        yield
        return
    mode = job["steering"]
    if mode not in ("native", "distilled"):
        raise ValueError(mode)
    env["FOGSPEED_STEERING"] = mode
    if mode == "native":
        yield
        return
    with tempfile.TemporaryDirectory(prefix="turn_") as tmp:
        socket = Path(tmp) / "server"
        if len(os.fsencode(socket)) >= 108:
            raise ValueError("Use a shorter TMPDIR for the steering socket")
        env["FOGSPEED_STEERING_SOCKET"] = str(socket)
        worker = dict(env, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if worker.get("FOGSPEED_LTF_OVERLAY"):
            worker["PYTHONPATH"] = worker["FOGSPEED_LTF_OVERLAY"]
        with (output / "steering.log").open("x") as log:
            process = subprocess.Popen(
                job["visual_controller"], cwd=job["cwd"], env=worker, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + 300
                while not socket.is_socket():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"Steering startup failed. See {log.name}")
                    time.sleep(0.25)
                yield
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def execute(job):
    for file in job.get("requires", []):
        if not Path(file).is_file():
            raise FileNotFoundError(file)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        FOGSPEED_PYTHON=sys.executable,
        UNI_ACC="full",
        UNIAD_SHIFT_FIX="0",
        TOKENIZERS_PARALLELISM="false",
    )
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if job.get("train") == "ltf" and env.get("FOGSPEED_LTF_OVERLAY"):
        env["PYTHONPATH"] = env["FOGSPEED_LTF_OVERLAY"]
    (output / "job.json").write_text(json.dumps(job, indent=2))
    for key, values in job.get("files", {}).items():
        (output / (key + ".json")).write_text(json.dumps(values, indent=2))
    env["FOGSPEED_CLIENT"] = str(output / "client.json")
    with (
        steering_service(job, output, env),
        service(job, output, env),
        (output / "driver.log").open("x") as log,
    ):
        process = subprocess.Popen(
            job["command"],
            cwd=job["cwd"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=None if "train" in job else 1800)
            if code != 0:
                raise RuntimeError(f"Driver failed. See {log.name}")
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            process.wait()
    if "train" in job:
        if not (output / "audit.json").is_file():
            raise RuntimeError("Missing distillation audit")
    else:
        report = json.loads((output / "run.json").read_text())
        if not report["log"] or report["outcome"] not in {
            "timeout",
            "complete",
            "off_route",
            "collision_lead",
            "collision_background",
            "stopped",
        }:
            raise RuntimeError(f"Invalid outcome in {output}")
    print(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=("drive", "record", "train"))
    ap.add_argument("key", help="Drive ID, recording row (1-based), ltf or uniad")
    ap.add_argument("--execute", action="store_true", help="Launch the job instead of printing it")
    args = ap.parse_args()
    if args.task == "train":
        selected = training(args.key)
    else:
        tasks = evaluation() if args.task == "drive" else recordings()
        selected = next((job for name, job in tasks if int(name) == int(args.key)), None)
        if selected is None:
            ap.error("Unknown job")
    if args.execute:
        execute(selected)
    else:
        print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
