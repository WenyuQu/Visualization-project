"""Small MAT fixtures verify the raw layer adds no inferred spatial positions."""
from pathlib import Path
import unittest,tempfile,subprocess,sys,json
import numpy as np
from scipy.io import savemat
from ulmvis.app import raw_points

class RawPositionTests(unittest.TestCase):
    def test_exact_positions_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'input';source.mkdir()
            records=np.array([[8,.1,.2,0],[8,.1,.2,1],[9,1.2,2.3,200],[8.2,.3,.4,np.nan],[np.nan,0,0,0]])
            cells=np.empty((1,2),dtype=object);cells[0,0]=records;cells[0,1]=np.ones((2,3))
            savemat(source/'tracks.mat',{'tracks':cells})
            out=root/'points'
            arguments=[str(Path(raw_points.__file__)), '--root',str(root),'--source',str(source),'--output',str(out)]
            # Carry the test interpreter's import paths into embedded Python as well as venv Python.
            wrapper='import sys,runpy;sys.path[:0]='+repr(sys.path)+';sys.argv='+repr(arguments)+';runpy.run_path(sys.argv[0],run_name="__main__")'
            result=subprocess.run([sys.executable,'-B','-c',wrapper],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            actual=np.load(out/'points_0000.npy')
            expected=records[:,[1,2,0]];expected=expected[np.isfinite(expected).all(axis=1)]
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(len(actual),4)
            manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['total_points'],4)
            self.assertEqual(len(manifest['records'][0]['rejected_cells']),1)
            self.assertEqual(manifest['records'][0]['nonfinite_xyz_rows'],1)

if __name__=='__main__':unittest.main()
