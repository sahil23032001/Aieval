"""Run an eval from the command line / CI with the settings saved in the app.

    python run_cli.py --dataset "MTDC chatbot evals" --name "nightly" --min-pass-rate 0.8
    python run_cli.py --ids P01,P02,P14          # just a few cases
    python run_cli.py --random 20                # 20 random cases (prints the set number)

Exits 1 if the pass rate is below --min-pass-rate. Results appear in the app.
"""
import argparse
import sys

import evalcore as ec

p = argparse.ArgumentParser()
p.add_argument("--dataset", help="dataset name (default: most recent)")
p.add_argument("--name", default="CLI run")
p.add_argument("--notes", default="")
p.add_argument("--ids", default="", help="comma-separated case IDs")
p.add_argument("--random", type=int, default=0, help="run N random cases")
p.add_argument("--seed", type=int, default=None, help="set number for --random (same number = same cases)")
p.add_argument("--min-pass-rate", type=float, default=0.0)
a = p.parse_args()

dss = ec.list_datasets()
ds = next((d for d in dss if d["name"] == a.dataset), dss[0]) if dss else sys.exit("No datasets")
cases = [c for c in ds["cases"] if c.runnable]
if a.ids:
    want = {x.strip() for x in a.ids.split(",")}
    cases = [c for c in cases if c.id in want]
if a.random:
    import random
    seed = a.seed if a.seed is not None else random.randint(1000, 9999)
    cases = random.Random(seed).sample(cases, min(a.random, len(cases)))
    print(f"Random set #{seed}")
bot, jc = ec.bot_config(), ec.judge_config()
print(f"{len(cases)} cases · bot {bot.url if bot.provider == 'http' else bot.provider} · judge {jc.provider}/{jc.model}")
rid = ec.start_run(a.name, ds, cases, bot, jc, [r for r in ec.list_rubrics() if r["enabled"]],
                   ec.get_setting("global_checks", []), a.notes, background=False,
                   progress=lambda d, t, r: print(f"  [{d}/{t}] {ec.status_of(r).upper():5} {r['case_id']:6} {r['error'][:70]}"))
run = ec.get_run(rid)
s = run["summary"]
print(f"\n{run['status']}: {s['passed']}/{s['cases']} passed ({s['pass_rate'] * 100:.1f}%), bot errors {s['errors']}")
for cat, b in sorted(s["categories"].items(), key=lambda kv: kv[1]["pass_rate"]):
    print(f"  {cat:<22} {b['passed']:>3}/{b['cases']:<3} {b['pass_rate'] * 100:5.0f}%")
sys.exit(1 if s["pass_rate"] < a.min_pass_rate else 0)
