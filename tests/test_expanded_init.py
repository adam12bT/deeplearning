from dataclasses import asdict
import unittest
import torch
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from training.prepare_expanded_init import expand_model


class ExpandedInitTests(unittest.TestCase):
    def fixture(self):
        cfg=CompositionalConfig(4,8,(2,2,2,2,2),1,2,16,0.)
        model=CompositionalTransformer(cfg).eval();fields=['sky','landform','ground','water','objects']
        meta=dict(condition_fields=fields,condition_names={f:['a','b'] for f in fields})
        parent=dict(config=asdict(cfg),conditions_metadata=meta,model_state=model.state_dict())
        new=dict(condition_fields=fields,condition_names={f:['a','b','c'] for f in fields})
        old=torch.rand(4,12);book=torch.cat([old,torch.rand(2,12)])
        return model,parent,new,old,book

    def test_preserves_old_logits_and_accepts_new_controls(self):
        model,parent,new,old,book=self.fixture();expanded=expand_model(parent,new,old,book).eval()
        tokens=torch.randint(0,4,(2,8));conditions=torch.zeros(2,5,dtype=torch.long)
        with torch.inference_mode():
            a,_=model(tokens,conditions);b,_=expanded(tokens,conditions)
        torch.testing.assert_close(a,b[:,:,:4],rtol=0,atol=0)
        _,loss=expanded(torch.randint(0,6,(2,8)),torch.full((2,5),2,dtype=torch.long))
        loss.backward();self.assertTrue(torch.isfinite(loss))

    def test_rejects_changed_old_token_meanings(self):
        _,p,n,o,b=self.fixture();b[0,0]+=1
        with self.assertRaises(ValueError):expand_model(p,n,o,b)

    def test_rejects_reordered_labels(self):
        _,p,n,o,b=self.fixture();n['condition_names']['ground']=['b','a','c']
        with self.assertRaises(ValueError):expand_model(p,n,o,b)


if __name__=='__main__':unittest.main()
