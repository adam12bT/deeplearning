"""GitHub launch errors show GitHub's own reason (never the token) and say what to fix."""
import unittest

import httpx

from backend.admin.github import GitHubError, GitHubLauncher


def launcher(status, body):
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    return GitHubLauncher('secret-token', 'adam12bT/deeplearning', 'train-kaggle.yml', 'main',
                          client=httpx.Client(transport=transport, headers={'Authorization': 'Bearer secret-token'}))


class GitHubErrorTests(unittest.TestCase):
    def test_missing_permission_shows_githubs_reason(self):
        with self.assertRaises(GitHubError) as caught:
            launcher(403, {'message': 'Resource not accessible by personal access token'}).dispatch({'run_id': 'x'})
        text = str(caught.exception)
        self.assertIn('Resource not accessible by personal access token', text)
        self.assertIn('Actions: Read and write', text); self.assertIn('adam12bT/deeplearning', text)
        self.assertNotIn('secret-token', text)

    def test_bad_token_says_it_is_wrong_or_expired(self):
        with self.assertRaisesRegex(GitHubError, 'wrong or expired.*Bad credentials'):
            launcher(401, {'message': 'Bad credentials'}).head_sha()

    def test_non_json_error_still_explains(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(403, text='<html>'))
        github = GitHubLauncher('t', 'o/r', 'w.yml', 'main', client=httpx.Client(transport=transport))
        with self.assertRaisesRegex(GitHubError, 'refused to start the training workflow. The GITHUB_TOKEN'):
            github.dispatch({})


if __name__ == '__main__':
    unittest.main()
