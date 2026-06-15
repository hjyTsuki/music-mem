import sys

from src.deepseek_client import simple_ping


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(simple_ping())


if __name__ == "__main__":
    main()
