"""Run scheduling and pose checks from check_alignment using the batch under review."""
import sys
from pathlib import Path
import check_alignment as checks
checks.src=Path(sys.argv[2])
checks.pose=checks.load_pose()
checks.test_pose()
checks.test_trace()
print("PASS timing")
