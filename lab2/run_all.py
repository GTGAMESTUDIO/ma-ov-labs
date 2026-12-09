import json

import exp_brent
import exp_compare
import exp_intervals
import exp_nonunimodal
import exp_scaling
from report_utils import RES


def main():
    summary = {}
    for module in (exp_intervals, exp_compare, exp_nonunimodal, exp_scaling, exp_brent):
        module.run(summary)
    RES.mkdir(exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                      encoding="utf-8")
    print("готово: results/summary.json")


if __name__ == "__main__":
    main()
