"""Connect the simulator's output directory to the policy process."""

import json
import os
from pathlib import Path
import sys
import time


def main(out):
    job = json.loads(Path(os.environ["FOGSPEED_CLIENT"]).read_text())
    if "request" in job:
        srv = Path(os.environ["ALP_SRV"])
        if not (srv / "ready").is_file():
            raise RuntimeError("Observer and planner process is not ready")
        request = dict(job["request"], out=str(out))
        with (srv / "ctl").open("w") as pipe:
            pipe.write(json.dumps(request) + "\n")
        pid = int((srv / "pid").read_text())
        while not (out / "srv_done").is_file():
            os.kill(pid, 0)
            time.sleep(0.1)
    else:
        os.chdir(job["cwd"])
        cmd = [*job["command"], "--output", str(out)]
        env = os.environ.copy()
        if job.get("overlay"):
            env["PYTHONPATH"] = job["overlay"]
        else:
            env.pop("PYTHONPATH", None)
        os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
