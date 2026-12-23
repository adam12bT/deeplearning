import itertools
import unittest
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from datasets.build_campsite_candidate import render_campsite
from datasets.generate_compositional import render_scene


class CampsitePlacementTests(unittest.TestCase):
    def test_complete_footprint_stays_off_water(self):
        successes=0
        for sky,ground,water,land in itertools.product(['day','night','dawn','sunset'],
                    ['grass','sand','rock'],['none','river','lake','ocean'],['plains','mountains','volcano']):
            for initial_seed in (92731,731102):
                for attempt in range(100):
                    seed=initial_seed+attempt*1000003
                    try:
                        im=render_campsite(dict(sky=sky,landform=land,ground=ground,
                                              water=water,objects='campsite'),seed)
                        break
                    except ValueError:continue
                else:self.fail('No legal foreground placement after bounded retries')
                self.assertTrue(im.info['placement_checked'])
                self.assertEqual(im.size,(64,64))
                self.assertEqual(im.info['visible_objects'],1)
                self.assertTrue(im.info['ground_placement_checked'])
                background=render_scene(dict(sky=sky,landform=land,ground=ground,water=water,objects='none'),
                                        seed,clean_edges=True,foreground_space=True)
                x,y=im.info['campsite_position']
                footprint=Image.new('L',(64,64))
                ImageDraw.Draw(footprint).rectangle((x-5,y-12,x+12,y+2),fill=255)
                mountain_buffer=ImageChops.invert(background.info['ground_mask']).filter(ImageFilter.MaxFilter(3))
                water_buffer=background.info['water_mask'].filter(ImageFilter.MaxFilter(3))
                self.assertIsNone(ImageChops.multiply(footprint,mountain_buffer).getbbox())
                self.assertIsNone(ImageChops.multiply(footprint,water_buffer).getbbox())
                successes+=1
        self.assertEqual(successes,288)


if __name__=='__main__':unittest.main()
