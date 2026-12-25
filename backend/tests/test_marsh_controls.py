"""A swamp prompt is refused clearly until a model trained with marsh is live."""
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from backend.services import BASE_CONTROLS, ServiceError, interpret, system_prompt
from backend.settings import Settings

SCENE = dict(sky='day', landform='plains', ground='marsh', water='lake', objects='trees')
WITH_MARSH = {**BASE_CONTROLS, 'ground': BASE_CONTROLS['ground'] + ['marsh']}


def groq(scene):
    content = json.dumps(dict(scene=scene, unsupported=[], explanation='A swamp.'))
    response = httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]},
                              request=httpx.Request('POST', 'https://api.groq.com'))
    mock = AsyncMock(); mock.__aenter__.return_value = mock; mock.post.return_value = response
    return patch('backend.services.httpx.AsyncClient', return_value=mock), mock


class MarshControlTests(unittest.IsolatedAsyncioTestCase):
    settings = Settings('key', 'model', None, 'owner/space', (), Path('unused'))

    def test_prompt_lists_everything_the_generator_draws(self):
        from datasets.generate_compositional import FIELDS
        text = system_prompt()
        for field, values in FIELDS.items():
            self.assertIn(f"{field}: {'/'.join(values)}", text)
        self.assertIn('swamp/bog/wetland/bayou/fen/mire -> ground=marsh', text)
        self.assertIn('Never combine ground=marsh with landform=mountains.', text)

    async def test_marsh_on_mountains_is_refused(self):
        patcher, _ = groq({**SCENE, 'landform': 'mountains'})
        with patcher, self.assertRaises(ServiceError) as caught:
            await interpret('a swamp in the mountains', self.settings, WITH_MARSH)
        self.assertEqual(caught.exception.status, 422)
        self.assertIn('never draws ground=marsh with landform=mountains', caught.exception.message)

    async def test_old_model_refuses_marsh_with_a_clear_message(self):
        patcher, _ = groq(SCENE)
        with patcher, self.assertRaises(ServiceError) as caught:
            await interpret('a swamp', self.settings)
        self.assertEqual((caught.exception.code, caught.exception.status), ('unsupported_scene', 422))
        self.assertIn('Understood ground=marsh', caught.exception.message)
        self.assertIn('deploy it from /admin', caught.exception.message)

    async def test_marsh_model_accepts_marsh(self):
        patcher, mock = groq(SCENE)
        with patcher:
            plan = await interpret('a swamp', self.settings, WITH_MARSH)
        self.assertEqual(plan.scene.ground, 'marsh')
        self.assertIn('marsh', mock.post.call_args.kwargs['json']['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()
