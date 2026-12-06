"""Run this checkout through the installed EP64 container deployment."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import subprocess
import sys


def main(options):
    loader = SourceFileLoader('ep64_deployment', '/opt/deepgemm-ep64/bin/python3')
    spec = spec_from_loader(loader.name, loader)
    deployment = module_from_spec(spec)
    loader.exec_module(deployment)

    entry = Path(__file__).resolve().with_name('run_megamoe_ep64.py')
    # Bind the installed launcher's revision checks and --repo to this checkout.
    # Its worker configuration, preflight, run lock and SSH transport stay deployed.
    deployment.REPO = entry.parents[1]
    if not callable(getattr(deployment, 'configured', None)):
        raise RuntimeError('The installed EP64 wrapper does not expose configured()')
    print(f'Using the installed EP64 wrapper for {deployment.REPO}', flush=True)
    return deployment.configured(entry, [], options)


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
