"""Start the execution kernel with a separate tutorial argument vector."""

import json
import os
import resource
import sys



if __name__ == "__main__":
    settings, script = json.loads(os.environ.pop("PY_DEALII_NOTEBOOK_RUN"))
    memory = settings["memory_mib"] * 1024**2
    cpu = settings["timeout_seconds"]
    for limit, value in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_CPU, cpu)):
        _, hard = resource.getrlimit(limit)
        if hard != resource.RLIM_INFINITY:
            value = min(hard, value)
        resource.setrlimit(limit, (value, value))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # Match the import search path of a script started in the bundle.
    sys.path[0] = os.getcwd()
    from ipykernel.kernelapp import IPKernelApp

    kernel = IPKernelApp.instance()
    kernel.initialize()
    sys.argv = [script, *settings["args"]]
    kernel.start()
