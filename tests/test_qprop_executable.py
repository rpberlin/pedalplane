"""Executable lookup remains independent of solver installation and cwd."""
import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from propeller_layout import resolve_qprop_executable

class ExecutableTests(unittest.TestCase):
    def test_explicit_path_with_spaces_becomes_absolute(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'solver files'/'qprop.exe';p.parent.mkdir();p.touch()
            self.assertEqual(resolve_qprop_executable(str(p)),str(p.resolve()))
    def test_bad_configuration_does_not_silently_use_another_solver(self):
        with patch('propeller_layout.shutil.which',return_value=None):
            with self.assertRaisesRegex(FileNotFoundError,'QPROP_EXE'):
                resolve_qprop_executable('missing-intentional-test-qprop.exe')
    def test_path_lookup_resolves_absolute(self):
        with patch.dict(os.environ,{},clear=True),patch('propeller_layout.shutil.which',return_value='/tmp/qprop.exe'):
            self.assertEqual(resolve_qprop_executable(),str(Path('/tmp/qprop.exe').resolve()))
    def test_absence_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True),patch('propeller_layout.shutil.which',return_value=None),patch('propeller_layout.Path.home',return_value=Path(d)):
            with self.assertRaisesRegex(FileNotFoundError,'Official downloads'):
                resolve_qprop_executable()
if __name__=='__main__':unittest.main()
