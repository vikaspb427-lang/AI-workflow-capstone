from part1.capstone_ingest import main as ingest_main
def run_example(input_folder, out="part1/features.csv"):
    return ingest_main(input_folder, out_path=out, n_top=10)

if __name__ == "__main__":
    import sys
    if len(sys.argv)<2:
        print("Usage: python -m part1.feature_engineering <input_folder>")
    else:
        run_example(sys.argv[1])
