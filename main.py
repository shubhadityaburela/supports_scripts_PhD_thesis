import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Run files")
    parser.add_index = parser.add_argument(
        "--run",
        choices=["Figure_1_1", "Figure_1_2", "Figure_1_6_1_7"],
        default="Figure_1_1",
        help="Which file run to execute"
    )
    args = parser.parse_args()

    print(f"Executing Pipeline for Run: {args.run}...")

    if args.run == "Figure_1_1":
        print("-> Running Figure_1_1.py...")
        subprocess.run(["python3", "Figure_1_1.py"], check=True)
    elif args.run == "Figure_1_2":
        print("-> Running Figure_1_2.py...")
        subprocess.run(["python3", "Figure_1_2.py"], check=True)
    elif args.run == "Figure_1_6_1_7":
        print("-> Running Figure_1_6_1_7.py...")
        subprocess.run(["python3", "Figure_1_6_1_7.py"], check=True)

    print("Execution finished.")


if __name__ == "__main__":
    main()