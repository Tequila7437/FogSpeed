"""Keep a frozen policy on one GPU, with a new trajectory for each request."""

from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import socket
import traceback


def cases(first, run):
    fd = os.environ.get("FOGSPEED_CASE_FD")
    if not fd:
        return run(Path(first))
    with socket.socket(fileno=int(fd)) as channel:
        with channel.makefile("rb") as inbox:
            for line in inbox:
                request = json.loads(line)
                if request is None:
                    return
                out = Path(request)
                with (out / "client.log").open("w", buffering=1) as fp:
                    with redirect_stdout(fp), redirect_stderr(fp):
                        try:
                            print("New trajectory", flush=True)
                            run(out)
                        except BaseException:
                            traceback.print_exc()
                            raise
                channel.sendall(b"DONE\n")
