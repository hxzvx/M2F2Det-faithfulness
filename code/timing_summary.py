"""Summarise run_timing.sh output: seconds per query and per image for the model alone vs the gate.
Usage: python timing_summary.py <M2F2_Det>/outputs/timing/DDVQA_timing.jsonl"""
import sys, json
import numpy as np
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
R = R[3:]   # drop the first image (3 queries): GPU warm-up
v = np.array([r['sec_verdict'] for r in R]); a = np.array([r['sec_answer'] for r in R]); e = np.array([r['sec_explain'] for r in R])
none = [r for r in R if r['hint'] == 'none']
t_alone = np.mean([r['sec_verdict'] + r['sec_answer'] + r['sec_explain'] for r in none])
out = {'queries_timed': len(R),
       'sec_verdict_query': [round(float(v.mean()), 3), round(float(v.std()), 3)],
       'sec_short_answer': [round(float(a.mean()), 3), round(float(a.std()), 3)],
       'sec_explanation': [round(float(e.mean()), 3), round(float(e.std()), 3)],
       'model_alone_per_image_sec (verdict+answer+explanation)': round(float(t_alone), 2),
       'gate_extra_per_image_sec (2 probe verdict queries)': round(float(2 * v.mean()), 2),
       'gate_total_per_image_sec': round(float(t_alone + 2 * v.mean()), 2),
       'overhead_pct': round(float(100 * 2 * v.mean() / t_alone), 1),
       'gpu_peak_gb': max(r['gpu_peak_gb'] for r in R)}
print(json.dumps(out, indent=2))
