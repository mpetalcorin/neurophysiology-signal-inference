from pathlib import Path
import argparse
from src.neuroflow import Config, execute, raw_intensity_demo, calibration_challenge

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Synthetic optical-neurophysiology benchmark")
    parser.add_argument("--out",default=str(Path(__file__).parent/"results"))
    parser.add_argument("--seed",type=int,default=20261228)
    parser.add_argument("--no-stress",action="store_true")
    args=parser.parse_args()
    result=execute(Config(seed=args.seed),args.out,not args.no_stress)
    raw=raw_intensity_demo(args.out)
    calibration_challenge(result['calibration']).to_csv(Path(args.out)/'calibration_challenge.csv',index=False)
    print('Raw intensity demonstration:', raw)
