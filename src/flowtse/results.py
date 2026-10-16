"""Final FlowTSE numbers across evaluation runs, as CSVs.

    python results.py

Reads every results/flowtse/test_attended_<w>s_hop<h>s_<vocoder>/summary.json (evaluate.py: overlapping
windows, label-aware overlap-add, scored per true attention segment and per listen against the exactly
attended talker).

results/flowtse/final_results.csv: the paper's Table 3 layout (FlowTSE without / with the phase
vocoder; PESQ, ESTOI, SI-SDR, OVRL at 16 kHz) for the main setting, 2 s windows every 1 s, each whole
test listen scored as one utterance, mean over the listens.

results/flowtse/final_results_detailed.csv: everything, one row per (system, vocoder, window, hop, scope)
  system  FlowTSE, plus reference rows on the same segments / listens: Mixture, Clean
  scope   "segments" = mean over the true attention segments >= MIN_SEG_S
          "listens"  = every test listen (rebuilt by the overlap-add) scored as one utterance, then averaged
Columns (empty where a metric does not apply):
  acc_pct, acc_left_pct, acc_right_pct   attended talker picked (waveform SI-SDR test; magnitude test
                                         for FlowTSE + pretrained Vocos, whose phase is not the reference's)
  acc_spk_pct                            attended talker picked by ECAPA speaker embedding
  si_sdr_8k, si_sdr_i_8k, pesq_nb_8k, stoi_8k, estoi_8k     8 kHz metrics against the attended talker
  coverage_pct                           attended time taken from a window of the attended talker
  pesq_wb_16k, estoi_16k, si_sdr_16k, ovrl, dnsmos, sim      the paper's metrics (16 kHz)
"""
import argparse
import csv
import json

import config as C

MAIN_WIN, MAIN_HOP, MAIN_SCOPE = 2, 1, "listens"   # the setting of final_results.csv
CSV_COLS = ["system", "vocoder", "win_s", "hop_s", "scope", "n", "acc_pct", "acc_left_pct", "acc_right_pct",
            "acc_spk_pct", "si_sdr_8k", "si_sdr_i_8k", "coverage_pct", "pesq_nb_8k", "stoi_8k", "estoi_8k",
            "pesq_wb_16k", "estoi_16k", "si_sdr_16k", "ovrl", "dnsmos", "sim"]


def pct(v):
    return None if v is None else 100 * v


def paper(p):
    """Paper-table entry -> 16 kHz columns."""
    p = p or {}
    return dict(pesq_wb_16k=p.get("PESQ"), estoi_16k=p.get("ESTOI"), si_sdr_16k=p.get("SI_SDR"),
                ovrl=p.get("OVRL"), dnsmos=p.get("DNSMOS"), sim=p.get("SIM"))


def export():
    runs = [json.loads(p.read_text()) for p in sorted(C.OUT_DIR.glob("test_attended_*s_hop*s_*/summary.json"))]
    runs = [s for s in runs if s.get("split") == "test" and s.get("unit") == "segments"]
    if not runs:
        raise SystemExit(f"no test_attended_<w>s_hop<h>s_<vocoder>/summary.json in {C.OUT_DIR}: run evaluate.py "
                         "first (the CSVs were left as they are)")
    rows, refs = [], {}
    for s in runs:
        o, bs, st = s["overall"], s["by_side"], s["streams"]
        acc = "acc_wav" if s["vocoder"] == "phase" else "acc"    # magnitude test for the pretrained Vocos
        base = dict(system="FlowTSE", vocoder=s["vocoder"], win_s=s["win_s"], hop_s=s["hop_s"])
        rows.append(base | dict(scope="segments", n=o["n"], acc_pct=pct(o[acc]), acc_left_pct=pct(bs["left"][acc]),
                                acc_right_pct=pct(bs["right"][acc]), acc_spk_pct=pct(o.get("acc_spk")),
                                si_sdr_8k=o["si_sdr"], si_sdr_i_8k=o["si_sdr_i"], coverage_pct=pct(s["coverage"]),
                                pesq_nb_8k=o.get("pesq"), stoi_8k=o.get("stoi"), estoi_8k=o.get("estoi"),
                                **paper(s.get("paper_table", {}).get("FlowTSE"))))
        rows.append(base | dict(scope="listens", n=len(st["per_stream"]), si_sdr_8k=st["si_sdr"],
                                si_sdr_i_8k=st["si_sdr_i"], coverage_pct=pct(s["coverage"]),
                                **paper(s.get("paper_table_streams", {}).get("FlowTSE"))))
        refs.setdefault((s["win_s"], s["hop_s"]), s)
    # reference rows on the same segments / listens: mixture and clean target (independent of the model)
    for (w, h), s in refs.items():
        o, pt, ps = s["overall"], s.get("paper_table", {}), s.get("paper_table_streams", {})
        n_l = len(s["streams"]["per_stream"])
        for name in ("Mixture", "Clean"):
            mix = name == "Mixture"
            base = dict(system=name, vocoder="", win_s=w, hop_s=h)
            rows.append(base | dict(scope="segments", n=o["n"], acc_pct=pct(o["mix_acc"]) if mix else None,
                                    si_sdr_8k=o["si_sdr_mix"] if mix else None, **paper(pt.get(name))))
            rows.append(base | dict(scope="listens", n=n_l, si_sdr_8k=s["streams"]["att_si_sdr_mix"] if mix else None,
                                    **paper(ps.get(name))))

    order = {"FlowTSE": 0, "Mixture": 1, "Clean": 2}
    rows.sort(key=lambda r: (order[r["system"]], r["vocoder"] != "phase", r["scope"] == "listens", r["win_s"], r["hop_s"]))

    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):          # missing / NaN -> empty cell
            return ""
        return f"{v:.4g}" if isinstance(v, float) else v
    out = C.OUT_DIR / "final_results_detailed.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, CSV_COLS)
        wr.writeheader()
        wr.writerows({c: fmt(r.get(c)) for c in CSV_COLS} for r in rows)
    print(f"{len(rows)} rows -> {out}")

    # ---- the paper's Table 3 layout
    table = []
    for voc, name in (("vocos", "Without Phase Vocoder"), ("phase", "With Phase Vocoder")):
        r = next((r for r in rows if r["system"] == "FlowTSE" and r["vocoder"] == voc and r["win_s"] == MAIN_WIN
                  and r["hop_s"] == MAIN_HOP and r["scope"] == MAIN_SCOPE), None)
        if r:
            table.append({"Method": name, "PESQ": r["pesq_wb_16k"], "ESTOI": r["estoi_16k"],
                          "SI-SDR": r["si_sdr_16k"], "OVRL": r["ovrl"]})
    out = C.OUT_DIR / "final_results.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, ["Method", "PESQ", "ESTOI", "SI-SDR", "OVRL"])
        wr.writeheader()
        wr.writerows({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()} for r in table)
    print(f"Table 3 layout ({MAIN_WIN:g} s windows every {MAIN_HOP:g} s, {MAIN_SCOPE}) -> {out}")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Write final_results.csv and final_results_detailed.csv from the "
                                        "test_attended_<w>s_hop<h>s_* evaluations.").parse_args()
    export()
