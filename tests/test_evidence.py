"""Unit tests for exclusive evidence identity and sample validation via the real runner."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
BUILD=pathlib.Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 else ROOT/"build"

class Evidence(unittest.TestCase):
    def test_repeated_run_id_preserves_prior_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd=[sys.executable,str(ROOT/"tools/run_benchmark.py"),"--build",str(BUILD),
                 "--variant","v0001","--output-root",tmp,"--run-id","collision-test","--allow-dirty"]
            first=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(first.returncode,0,first.stdout+first.stderr)
            run=pathlib.Path(tmp)/"q8-dot/v0001/collision-test"
            self.assertEqual(json.loads((run/"summary.json").read_text())["status"],"completed")
            before={p.name:p.read_bytes() for p in run.iterdir()}
            second=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(second.returncode,0)
            self.assertEqual(before,{p.name:p.read_bytes() for p in run.iterdir()})

if __name__=="__main__":
    unittest.main()
