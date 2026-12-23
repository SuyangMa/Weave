import os
import sys


def main():
    args = [
        "vllm",
        "serve",
        *sys.argv[1:],
        "--enable-prefix-caching",
        "--no-async-scheduling",
        "--scheduler-cls",
        "weave.probe.PrefixScheduler",
    ]
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
