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

    def test_prompt_lists_only_what_the_live_model_knows(self):
        self.assertIn('ground: grass/sand/rock;', system_prompt())
        self.assertIn('Swamps/marshes/wetlands are unsupported', system_prompt())
        self.assertIn('ground: grass/sand/rock/marsh;', system_prompt(WITH_MARSH))
        self.assertIn('never with mountains or volcano', system_prompt(WITH_MARSH))

    async def test_old_model_refuses_marsh_with_a_clear_message(self):
        patcher, _ = groq(SCENE)
        with patcher, self.assertRaises(ServiceError) as caught:
            await interpret('a swamp', self.settings)
        self.assertEqual((caught.exception.code, caught.exception.status), ('unsupported_scene', 422))
        self.assertIn('ground=marsh', caught.exception.message)

    async def test_marsh_model_accepts_marsh(self):
        patcher, mock = groq(SCENE)
        with patcher:
            plan = await interpret('a swamp', self.settings, WITH_MARSH)
        self.assertEqual(plan.scene.ground, 'marsh')
        self.assertIn('marsh', mock.post.call_args.kwargs['json']['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()
