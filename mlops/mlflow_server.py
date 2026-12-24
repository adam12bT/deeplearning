"""Start a local MLflow dashboard on the same SQLite store used by training."""
import subprocess
import sys
from mlops.tracking import local_directory,local_tracking_uri

if __name__=='__main__':
    artifacts=local_directory()/'files';artifacts.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-m','mlflow','server','--backend-store-uri',local_tracking_uri(),
        '--default-artifact-root',artifacts.as_uri(),'--host','127.0.0.1','--port','5000','--workers','1'],check=True)
