"""Checks scoring invariants and the data alignment failure modes."""
import csv, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation'))
import common_evaluate as ce
ce.nltk.data.path.insert(0,str(ROOT/'evaluation/nltk_data'))

class CommonEvaluationTests(unittest.TestCase):
    def test_perfect_beats_unrelated_and_empty(self):
        refs=['small left pleural effusion is present','normal heart size with clear lungs','right lower lung opacity is visible']
        perfect,_=ce.score_reports(refs,refs)
        unrelated,_=ce.score_reports(refs,['zebra taxi orange river']*3)
        empty,_=ce.score_reports(refs,['']*3)
        for metric in ce.ALL_METRICS:
            self.assertGreater(perfect[metric],unrelated[metric],metric)
            self.assertAlmostEqual(empty[metric],0.,places=10,msg=metric)
        self.assertEqual(empty['unique_reports'],0)
        self.assertEqual(empty['empty_reports'],3)
        self.assertAlmostEqual(perfect['BLEU-4'],1.)
        self.assertAlmostEqual(perfect['ROUGE-L-F1'],1.)
    def test_order_invariance_and_per_case_mean(self):
        refs=['small left pleural effusion is present','normal heart size with clear lungs','right lower lung opacity is visible']
        pred=[refs[1],refs[1],refs[2]]
        a,vals=ce.score_reports(refs,pred)
        b,_=ce.score_reports(refs[::-1],pred[::-1])
        for metric in ce.ALL_METRICS:self.assertAlmostEqual(a[metric],b[metric],places=12)
        for metric in ce.MEAN_METRICS:self.assertAlmostEqual(a[metric],np.mean(vals[metric]),places=12)
    def test_id_alignment_and_reject_corruption(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'backups/common_evaluation_20261115') as tmp:
            a=Path(tmp)/'a.csv';b=Path(tmp)/'b.csv'
            rows=[{'report_id':'01','reference_report':'Clear lungs.','generated_report':'clear lungs'}, {'report_id':'02','reference_report':'Left opacity.','generated_report':'opacity'}]
            ce.write_csv(a,rows);ce.write_csv(b,rows[::-1])
            ids,refs,preds=ce.aligned_exports({'a':a,'b':b},2)
            self.assertEqual(ids,['01','02']);self.assertEqual(preds['a'],preds['b'])
            bad=[dict(r) for r in rows];bad[0]['reference_report']='Different reference';ce.write_csv(b,bad)
            with self.assertRaisesRegex(ValueError,'reference text differs'):ce.aligned_exports({'a':a,'b':b},2)
            ce.write_csv(b,rows+[rows[0]])
            with self.assertRaisesRegex(ValueError,'duplicate'):ce.read_rows(b)
            ce.write_csv(b,rows[:1])
            with self.assertRaisesRegex(ValueError,'IDs differ'):ce.aligned_exports({'a':a,'b':b},2)
    def test_synonyms_enabled_and_normalization(self):
        self.assertTrue(ce.wordnet.synsets('lung'))
        self.assertEqual(ce.normalize('  Clear\n LUNGS  '),'clear lungs')

if __name__=='__main__':unittest.main(verbosity=2)
