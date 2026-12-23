import itertools
import unittest
from PIL import ImageChops, ImageFilter
from datasets.build_snow_candidate import render_snow


class SnowPlacementTests(unittest.TestCase):
    def test_requested_props_and_clear_footprints(self):
        for sky,land,water,obj in itertools.product(['day','night','dawn','sunset'],['plains','mountains'],
                ['none','frozen_lake'],['none','trees','igloo','igloo_trees']):
            labels=dict(sky=sky,landform=land,ground='snow',water=water,objects=obj)
            for attempt in range(100):
                try:im=render_snow(labels,92731+attempt*1000003);break
                except ValueError:continue
            else:self.fail(str(labels))
            self.assertEqual(im.info['igloos'],int(obj in ('igloo','igloo_trees')))
            self.assertEqual(im.info['trees']>=2,obj in ('trees','igloo_trees'))
            bad=ImageChops.lighter(ImageChops.invert(im.info['ground_mask']),im.info['water_mask']).filter(ImageFilter.MaxFilter(3))
            boxes=im.info['placement_boxes']
            for a,b,c,d in boxes:self.assertIsNone(bad.crop((a,b,c+1,d+1)).getbbox())
            for first,second in itertools.combinations(boxes,2):
                a,b,c,d=first;e,f,g,h=second
                self.assertTrue(c<e or a>g or d<f or b>h)

    def test_rejects_invalid_labels(self):
        with self.assertRaises(ValueError):
            render_snow(dict(sky='day',landform='volcano',ground='sand',water='none',objects='igloo'),1)


if __name__=='__main__':unittest.main()
