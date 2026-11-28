"""Synthetic fixtures test data auditing only; they are never training data."""
import csv
from pathlib import Path
import tempfile
import unittest
import yaml
from PIL import Image
from fyp.train_player_detector_reviewed import audit


class TrainingGuardTests(unittest.TestCase):
    def build(self,root,leak=False):
        rows=[]
        for i,split in enumerate(('train','val','test')):
            (root/split/'images').mkdir(parents=True);(root/split/'labels').mkdir()
            Image.new('RGB',(20,20),(i*70,10,20)).save(root/split/'images/frame.png')
            (root/split/'labels/frame.txt').write_text('0 .5 .5 .1 .1\n1 .5 .5 .5 .8\n')
            rows.append(dict(image=f'{split}/images/frame.png',source_group='same' if leak else str(i),split=split,reviewed='true',hard_negative='true'))
        with (root/'source_groups.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        data=root/'data.yaml';data.write_text(yaml.safe_dump(dict(path=str(root),train='train/images',val='val/images',test='test/images',names={0:'ball',1:'player'},annotation_policy='all_active_players_both_teams')))
        return data

    def test_missing_dataset_blocks_training(self):
        self.assertEqual(audit(Path('not_a_real_detector_dataset/data.yaml'))['status'],'blocked')

    def test_source_disjoint_reviewed_data_passes_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            data=self.build(Path(folder));self.assertEqual(audit(data)['status'],'ready')

    def test_source_video_leakage_blocks_training(self):
        with tempfile.TemporaryDirectory() as folder:
            data=self.build(Path(folder),True);report=audit(data)
            self.assertEqual(report['status'],'blocked');self.assertTrue(any('leaks' in error for error in report['errors']))

    def test_selected_team_only_labels_are_not_detector_training(self):
        with tempfile.TemporaryDirectory() as folder:
            data=self.build(Path(folder));value=yaml.safe_load(data.read_text());value['annotation_policy']='selected_team_only';data.write_text(yaml.safe_dump(value))
            self.assertEqual(audit(data)['status'],'blocked')


if __name__=='__main__':unittest.main()
