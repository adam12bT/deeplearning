from PIL import ImageChops
from datasets.preview_matched_objects import matched_group


def valid_group(background,start):
    for seed in range(start,start+200):
        try:return matched_group(background,seed)
        except ValueError:continue
    raise AssertionError('No valid matched group')


def test_matched_variants_keep_sky_and_water_identical():
    background=dict(sky='day',landform='mountains',ground='grass',water='river')
    images,masks=valid_group(background,732001)
    assert set(images)=={'none','trees','settlement','campsite'}
    base=images['none']
    for name,image in images.items():
        assert image.size==(64,64)
        assert not ImageChops.difference(base.crop((0,0,64,24)),image.crop((0,0,64,24))).getbbox()
        assert not ImageChops.multiply(masks[name],base.info['water_mask']).getbbox()


def test_snow_has_no_campsite_variant():
    images,_=valid_group(dict(sky='night',landform='plains',ground='snow',water='none'),737001)
    assert set(images)=={'none','trees','igloo','igloo_trees'}
