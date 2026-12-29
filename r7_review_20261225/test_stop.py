import unittest
import numpy as np
from stop_coverage import occurrences


class StopCoverage(unittest.TestCase):
    def test_standstill_not_a_restart(self):
        x=np.zeros((120,3),'f')
        x[40:75,0]=.55
        self.assertEqual(list(occurrences(x)),[])

    def test_stop_turn_and_launch(self):
        x=np.zeros((120,3),'f')
        x[10:40,0]=.45
        x[15:24,2]=-.2
        x[80:,0]=.55
        e,=occurrences(x)
        self.assertEqual(e['duration'],40)
        self.assertTrue(e['preceded_by_turn'] and e['full_first'] and e['straight'])
        x[80:85,0]=.07
        e,=occurrences(x)
        self.assertFalse(e['full_first'])
        self.assertTrue(e['full_ten'])
