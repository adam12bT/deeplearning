"""Start the Kaggle training workflow and read its launch status from GitHub."""
import httpx

API = 'https://api.github.com'


class GitHubError(RuntimeError):
    pass


class GitHubLauncher:
    def __init__(self, token, repository, workflow, ref, client=None):
        self.repository = repository; self.workflow = workflow; self.ref = ref
        self.client = client or httpx.Client(timeout=20., headers={
            'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28'})
        self.configured = bool(token)

    def _check(self, response, action):
        try:   # GitHub's own reason, e.g. "Resource not accessible by personal access token"; never the token
            reason = str(response.json().get('message') or '')[:200]
        except ValueError:
            reason = ''
        said = f' GitHub said: "{reason}".' if reason else ''
        if response.status_code == 401:
            raise GitHubError(f'GitHub rejected the GITHUB_TOKEN secret to {action}: it is wrong or expired.{said} '
                              'Create a new token and update the Space secret.')
        if response.status_code == 403:
            raise GitHubError(f'GitHub refused to {action}.{said} The GITHUB_TOKEN needs access to '
                              f'{self.repository} with Actions: Read and write (fine-grained token, made by the '
                              'repository owner, with that repository selected).')
        if response.status_code == 404:
            raise GitHubError(f'GitHub could not find the workflow or branch to {action}. '
                              f'Is {self.workflow} on the {self.ref} branch?')
        if response.status_code >= 400:
            raise GitHubError(f'GitHub error {response.status_code} while trying to {action}.')
        return response

    def head_sha(self):
        response = self._check(self.client.get(f'{API}/repos/{self.repository}/commits/{self.ref}'),
                               'read the branch')
        return response.json()['sha']

    def dispatch(self, inputs):
        self._check(self.client.post(f'{API}/repos/{self.repository}/actions/workflows/{self.workflow}/dispatches',
                                     json=dict(ref=self.ref, inputs={k: str(v) for k, v in inputs.items()})),
                    'start the training workflow')

    def launch_status(self, run_id):
        """The workflow run named 'Train <run_id>', or None if not found yet."""
        response = self.client.get(f'{API}/repos/{self.repository}/actions/workflows/{self.workflow}/runs',
                                   params=dict(event='workflow_dispatch', per_page=30))
        if response.status_code != 200: return None
        for run in response.json().get('workflow_runs', []):
            if run.get('display_title') == f'Train {run_id}':
                return dict(status=run.get('status'), conclusion=run.get('conclusion'), url=run.get('html_url'))
        return None
