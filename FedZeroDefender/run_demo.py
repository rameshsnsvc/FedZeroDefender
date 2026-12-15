from main import main
from datetime import datetime

if __name__ == "__main__":
    main(["--out", "results/demo_" + datetime.now().strftime("%Y%m%d_%H%M%S")])
