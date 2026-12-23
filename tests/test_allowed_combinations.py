import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from datasets.validate_compositional import validate


class AllowedCombinationTests(unittest.TestCase):
    def fixture(self,root):
        fields=['sky','landform','ground','water','objects']
        rows=[dict(zip(fields,values)) for values in [('day','plains','snow','none','none'),
                                                      ('night','mountains','snow','none','none')]]
        schema=dict(schema_version=2,condition_fields=fields,condition_names={
            'sky':['day','night'],'landform':['plains','mountains'],'ground':['snow'],
            'water':['none'],'objects':['none']},heldout_rules=[],per_combination=2,allowed_combinations=rows)
        entries=[]
        for labels in rows:
            for split in ['train','val']:
                i=len(entries);name=f'sample_{i}.png';path=Path(split)/name
                (root/split).mkdir(exist_ok=True)
                Image.new('RGB',(64,64),(i+10,30,40)).save(root/path)
                entries.append(dict(**labels,filename=name,path=path.as_posix(),split=split,
                                    seed=i,visible_objects=0,water_pixels=0))
        (root/'manifest.json').write_text(json.dumps(entries))
        return schema

    def check(self,change,passes):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);schema=self.fixture(root);change(schema)
            (root/'schema.json').write_text(json.dumps(schema))
            if passes:self.assertEqual(validate(root,write_report=False)['combinations'],2)
            else:
                with self.assertRaises(AssertionError):validate(root,write_report=False)

    def test_explicit_sparse_combinations(self):self.check(lambda s:None,True)
    def test_cartesian_default_still_strict(self):self.check(lambda s:s.pop('allowed_combinations'),False)
    def test_unlisted_combination_rejected(self):self.check(lambda s:s['allowed_combinations'].pop(),False)
    def test_duplicate_allowed_combination_rejected(self):
        self.check(lambda s:s['allowed_combinations'].append(s['allowed_combinations'][0]),False)
    def test_heldout_leakage_rejected(self):self.check(lambda s:s.update(heldout_rules=[{'sky':'night'}]),False)


if __name__=='__main__':unittest.main()
