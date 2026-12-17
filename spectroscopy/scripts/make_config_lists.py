#!/usr/bin/env python3
"""Scan all 4 chains of campaign-32x4 and build verified config lists with expected plaquettes."""
import json
from pathlib import Path

CAMPAIGN_ROOT = Path("/home/vjordan/Code/quda-thermalize-32/campaign-32x4")
OUT_DIR = Path("/home/vjordan/VibeLQCD/scale_and_pion/results")
CHAINS = ["chain-above-1", "chain-above-2", "chain-below-1", "chain-below-2"]

def main():
    records = []
    per_chain = {}
    for cid in CHAINS:
        cdir = CAMPAIGN_ROOT / cid / "configs"
        mpath = cdir / "manifest.jsonl"
        manifest_map = {}
        if mpath.exists():
            for line in mpath.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                manifest_map[d["filename"]] = d
        chain_recs = []
        for f in sorted(cdir.glob("cfg_*.bin")):
            if f.stat().st_size != 603979776:
                continue
            m = manifest_map.get(f.name)
            traj = int(f.stem.split("_")[1])
            plaq = float(m["plaquette"]) if m and "plaquette" in m else -1.0
            chain_recs.append((cid, traj, str(f), plaq))
        per_chain[cid] = chain_recs
        records.extend(chain_recs)

    # Round-robin interleave across the 4 chains so even partial progress is balanced across all 4 chains!
    max_len = max(len(v) for v in per_chain.values())
    interleaved = []
    for i in range(max_len):
        for cid in CHAINS:
            if i < len(per_chain[cid]):
                interleaved.append(per_chain[cid][i])

    all_path = OUT_DIR / "configs_all_interleaved.txt"
    with all_path.open("w") as fp:
        fp.write("# chain_id trajectory path expected_plaq\n")
        for cid, traj, path, plaq in interleaved:
            fp.write(f"{cid} {traj} {path} {plaq:.17g}\n")

    # Also write a stride-2 subset (dn=20 trajectories, ~177 configs) and validation subset (8 configs, 2/chain)
    stride2_path = OUT_DIR / "configs_dn20_interleaved.txt"
    with stride2_path.open("w") as fp:
        fp.write("# chain_id trajectory path expected_plaq\n")
        for cid, traj, path, plaq in interleaved:
            if (traj - 4450) % 20 == 0:
                fp.write(f"{cid} {traj} {path} {plaq:.17g}\n")

    val_path = OUT_DIR / "configs_val8.txt"
    with val_path.open("w") as fp:
        fp.write("# chain_id trajectory path expected_plaq\n")
        for cid in CHAINS:
            if len(per_chain[cid]) >= 2:
                for rec in [per_chain[cid][0], per_chain[cid][len(per_chain[cid]) // 2]]:
                    fp.write(f"{rec[0]} {rec[1]} {rec[2]} {rec[3]:.17g}\n")

    print(f"Total archived configs: {len(interleaved)}")
    for cid in CHAINS:
        rs = per_chain[cid]
        print(f"  {cid}: {len(rs)} configs (traj {rs[0][1]}..{rs[-1][1]})")
    print(f"Wrote {all_path}, {stride2_path}, {val_path}")

if __name__ == "__main__":
    main()
