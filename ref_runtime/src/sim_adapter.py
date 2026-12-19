"""Compatibility wrapper for integration diagnostics; never a functional gate."""
import json
from pathlib import Path

import numpy as np

from student_adapter import StudentAdapter


class StudentSmokeAdapter(StudentAdapter):
    def __init__(self, normalizer, checkpoint):
        super().__init__(normalizer, checkpoint, manifest=None, count=1,
                         guidance_scale=0.0, allow_smoke=True)

    def step(self, step, state, velocity_valid, bank, now, defaults, scales, teacher_action):
        # The recorder's old signature is retained; teacher_action is never used.
        return super().step(state, velocity_valid, bank, now, defaults, scales,
                            np.array([[.5, 0., 0.]], np.float32))

    def finish(self, output, alive, counts):
        report = dict(self.diagnostics(), kind='integration_only_not_functional_acceptance',
                      alive_at_end=bool(alive[0]), simulated_control_steps=int(counts[0]))
        (Path(output)/'student_smoke.json').write_text(json.dumps(report, indent=2)+'\n')
        print('STUDENT_SMOKE', json.dumps(report), flush=True)
        if self.student_steps < 4 or self.replans < 1:
            raise RuntimeError('Integration diagnostic did not execute a student block')
