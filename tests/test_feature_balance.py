import unittest
import torch
from torch.utils.data import DataLoader,TensorDataset
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from training.feature_balance import group,region_weights,sampling_weights,MASSES
from training.train_compositional import run_epoch


class FeatureBalanceTests(unittest.TestCase):
    def test_sampling_profiles_have_requested_group_mass(self):
        groups=torch.tensor([0,0,0,1,1,2,3,4,5])
        for masses in (MASSES,[1/6]*6):
            weights,_=sampling_weights(groups,masses)
            observed=torch.stack([weights[groups==i].sum() for i in range(6)])
            torch.testing.assert_close(observed,torch.tensor(masses,dtype=torch.double))
        with self.assertRaises(ValueError):sampling_weights(groups,[1]*6)
    def test_igloo_region_gets_attention_without_reweighting_sky(self):
        row=dict(ground='snow',objects='igloo',placement_boxes=[[16,40,23,47]])
        weights=region_weights(row).reshape(32,32)
        self.assertTrue(torch.equal(weights[20:24,8:12],torch.full((4,4),4.)))
        self.assertEqual(float(weights[0,0]),1.)
        self.assertEqual(group(row),4)

    def test_macro_does_not_follow_majority_count(self):
        torch.manual_seed(1)
        model=CompositionalTransformer(CompositionalConfig(8,4,(2,2,2,2,2),1,2,8,0.)).eval()
        tokens=torch.randint(0,8,(3,4));conditions=torch.zeros(3,5,dtype=torch.long)
        weights=torch.ones(3,4);groups=torch.tensor([0,0,4])
        loader=DataLoader(TensorDataset(tokens,conditions,weights,groups),batch_size=3)
        with torch.inference_mode():
            logits,_=model(tokens,conditions)
            losses=torch.nn.functional.cross_entropy(logits.transpose(1,2),tokens,reduction='none').mean(1)
        expected=float((losses[:2].mean()+losses[2])/2)
        self.assertAlmostEqual(run_epoch(model,loader,torch.device('cpu'),macro=True),expected,places=6)


if __name__=='__main__':unittest.main()
