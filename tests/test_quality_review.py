import unittest
from evaluation.quality_review import FIELDS, RATINGS, summarize


class QualityReviewTests(unittest.TestCase):
    def row(self, **changes):
        return dict(model='large',stratum='unseen_combination',
                    **{k:'1' for k in RATINGS},**changes)

    def test_partial_reviews_do_not_imply_success(self):
        row=self.row(); row['sky_correct']=''
        self.assertEqual(summarize([row]),[])

    def test_denominators_and_joint_success(self):
        a=self.row();a['shape_defect']='0'
        b=self.row();b['water_correct']='0'
        result=summarize([a,b])[0]
        self.assertEqual(result['reviewed'],2)
        self.assertEqual(result['all_features_correct'],.5)
        self.assertEqual(result['feature_accuracy']['water'],.5)
        self.assertEqual(result['shape_defect_rate'],.5)

    def test_reject_non_binary(self):
        row=self.row();row['shape_defect']='2'
        with self.assertRaises(ValueError):summarize([row])


if __name__=='__main__':unittest.main()
