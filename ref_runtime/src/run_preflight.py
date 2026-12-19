"""Run CPU component regressions and issue a source-bound receipt, not a walking score."""
import argparse
import importlib.metadata
from pathlib import Path
import sys
import unittest

from runtime_contract import source_manifest, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    source=Path(__file__).resolve().parent
    suite=unittest.defaultTestLoader.discover(str(source/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    receipt={'kind':'zkydp_v2_component_checks','passed':result.wasSuccessful() and not result.skipped,
             'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
             'skipped':len(result.skipped),'source_sha256':source_manifest(source),
             'python':sys.version,'torch':importlib.metadata.version('torch'),
             'scope':'CPU regressions and recorder-hook compilation; no trained closed-loop rollout'}
    write_json(args.output,receipt)
    return 0 if receipt['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
