"""Exercise local interprocess communication without models or external data."""

import argparse
import ast
from contextlib import redirect_stdout
from functools import lru_cache
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from experiments import observers, run


@lru_cache(None)
def argument_parser(filename):
    """Load only the command-line definition, skipping GPU imports."""
    tree = ast.parse(Path(filename).read_text())
    (fn,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and "ArgumentParser(" in ast.unparse(n)
    ]
    start = next(i for i, node in enumerate(fn.body) if "ArgumentParser(" in ast.unparse(node))
    stop = next(i for i, node in enumerate(fn.body) if "parse_args(" in ast.unparse(node))
    block = fn.body[start:stop]
    for node in block:
        if not isinstance(node, ast.Assign) and "add_argument" not in ast.unparse(node):
            raise ValueError(f"Unexpected statement in {filename}")
    namespace = dict(argparse=argparse, os=os, sys=sys, Path=Path, __file__=filename)
    exec(compile(ast.Module(block, []), filename, "exec"), namespace)
    return namespace.get("ap") or namespace["parser"]


def parse(command, client=False):
    script, *flags = command[2:]
    argument_parser(script).parse_args(flags + (["--output", "unused"] if client else []))


class LaunchTests(unittest.TestCase):
    def test_command_lines(self):
        from itertools import chain

        n = 0
        for rid, job in chain(run.evaluation(), run.recordings()):
            with self.subTest(rid=rid):
                parse(job["command"])
                if "server" in job:
                    parse(job["server"])
                if "command" in job["files"]["client"]:
                    parse(job["files"]["client"]["command"], client=True)
            n += 1
        self.assertEqual(n, 4058 + 308)
        for policy in ("ltf", "uniad"):
            parse(run.training(policy)["command"])

    def test_training_pools(self):
        groups = observers.pools()
        self.assertEqual(sum(map(len, groups.values())), 500)
        for key in ("ft", "ftd"):
            command = observers.training(key, 42)
            main = str(observers.BASE / "patches/train_twin.py")
            args = argument_parser(main).parse_args(command[6:])
            self.assertEqual(args.pairs_dir.split(","), ["data/twin_pairs_" + g for g in groups])
            self.assertEqual(args.weathers, "sfog,sfogb")
            self.assertEqual((args.max_steps, args.seed, args.lora_rank), (450, 42, 16))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "Named pipes require POSIX")
    def test_pipe(self):
        server = """
import json, os
from pathlib import Path
folder = Path(os.environ["ALP_SRV"])
os.mkfifo(folder / "ctl")
(folder / "pid").write_text(str(os.getpid()))
(folder / "ready").touch()
with (folder / "ctl").open() as inp:
    request = json.loads(inp.readline())
out = Path(request.pop("out"))
assert request == {"speed": 5.0}
(out / "srv_done").touch()
"""
        driver = """
from pathlib import Path
import subprocess, sys
out = Path(sys.argv[1])
subprocess.run(["bash",sys.argv[2],"0",str(out)],check=True,timeout=8)
assert (out / "srv_done").exists()
(out / "run.json").write_text('{"log":[{"t":0}],"outcome":"stopped"}')
"""
        with TemporaryDirectory(prefix="fog test ") as tmp:
            out = Path(tmp) / "paired run"
            job = dict(
                output=str(out),
                cwd=tmp,
                server=[sys.executable, "-c", server],
                command=[sys.executable, "-c", driver, str(out), str(run.HERE / "dispatch.sh")],
                files={"client": {"request": {"speed": 5.0}}},
            )
            with redirect_stdout(io.StringIO()):
                run.execute(job)
            self.assertTrue((out / "job.json").is_file())
            with self.assertRaises(FileExistsError):
                run.execute(job)

    @unittest.skipUnless(os.name == "posix", "Camera inputs use symbolic links")
    def test_camera_timing(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "frames"
            source.mkdir()
            stamps = [2_680_000, 2_720_000, 2_801_000, 2_900_000, 3_000_000, 3_100_000]
            for i in range(len(stamps)):
                (source / str(i)).write_bytes(b"sample")

            class NuScenesFixture:
                scene = [dict(name="test", first_sample_token="a")]

                def get(self, kind, token):
                    if kind == "sample":
                        return dict(timestamp=0, data=dict.fromkeys(observers.CAMERAS, "0"))
                    i = int(token)
                    return {"timestamp": stamps[i], "next": str(i + 1) if i + 1 < len(stamps) else ""}

                def get_sample_data_path(self, token):
                    return str(source / token)

            pairs = observers.extract(NuScenesFixture(), ["test"], Path(temp) / "pool")
            self.assertEqual(len(pairs), 12)
            self.assertEqual([pairs[f"000{i}_0.jpg"]["src"] for i in range(4)], ["0", "2", "3", "4"])


if __name__ == "__main__":
    unittest.main()
