#!/usr/bin/env python3
"""Rewrite 50 SciFact test claims in casual, lay wording and re-run retrieval.

SciFact claims are written by experts and reuse the papers' terminology, while
claims seen online are usually phrased casually. This script measures how much
BM25, Dense (bge-base) and the default Hybrid lose when the same 50 claims are
asked in everyday words. The 50 claims were drawn with random.seed(18) from the
300 test claims; the casual versions were written by hand (with Claude's help),
keeping each claim's meaning, negation and direction. Named genes, proteins and
drugs are kept (a post online would still name them); general jargon is
replaced with everyday words.

Usage: HF_HUB_OFFLINE=1 uv run python scripts/eval_casual_queries.py
"""

# The CASUAL table holds one full sentence per line; wrapping them hurts readability.
# ruff: noqa: E501

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_rrf import PROJECT_ROOT, TOP_K, _service  # noqa: E402

from paperlens.hybrid import reciprocal_rank_fusion  # noqa: E402
from paperlens.metrics import ndcg_at_k  # noqa: E402

CASUAL = {
    "13": "About 5% of babies who die around birth die because they were born too small.",
    "249": "Taking the bile acid CDCA makes your body burn fewer calories.",
    "268": "Being out in the cold makes your body build more of the fat that burns energy.",
    "274": "Using nicotine patches or gum together with quit-smoking pills helps more people stay off cigarettes for a whole year than varenicline alone.",
    "338": "The steroid dexamethasone lowers the chance of bleeding after surgery.",
    "386": "Most mistakes nurses make when giving drugs through an IV happen when they inject it all at once or when the medicine needs several steps to prepare.",
    "411": "Kids who have seizures from a high fever are more likely to get epilepsy later.",
    "431": "Brain cells die because FoxO3a gets switched on by oxidative stress.",
    "439": "In zebrafish embryos, the Pk protein ends up on the front side of the cells that become the nervous system.",
    "440": "In zebrafish embryos, the Pk protein ends up on the front side of the cells that form the early backbone.",
    "478": "Immune T cells missing the Golli protein tend to become lazy and unresponsive when there is too much calcium inside them.",
    "502": "Making crowded maternity hospitals better organized actually makes them less efficient.",
    "507": "Parasitic worms mess with the immune system and help tuberculosis bacteria grow.",
    "508": "Scientists can only get blood stem cells to about 50% purity.",
    "513": "Being really fit makes you more likely to die.",
    "528": "People with the spinal cord disease caused by the HTLV-1 virus make antibodies that also attack a part of the virus's Tax protein.",
    "533": "Having too much clotting protein in your blood makes leg artery bypass grafts more likely to clog.",
    "552": "Gut immune cells that react to gluten pile up in the small intestine after celiac patients start a gluten-free diet.",
    "554": "When immune cells die after being triggered by antibody clumps, they release a danger-signal protein called HMGB1.",
    "560": "The immune system makes both cells that cause inflammation and cells that calm it down.",
    "593": "Heart failure has gone down by 10% in women since 1979.",
    "628": "The HTLV-1 virus is most common in people of African descent.",
    "641": "Talk therapy can really help people who can't sleep.",
    "644": "Taking insulin makes your kidneys more likely to fail.",
    "684": "Removing the clpC gene from a common soil bacterium doesn't change how well it forms spores.",
    "715": "Even small amounts of the tiny RNA miR7a can switch off genes and do something in the ovaries.",
    "718": "Across many species, DNA regions that are loosely packed also have fewer chemical tags on them.",
    "723": "The protein Ly49Q helps white blood cells find their way to infected or inflamed spots in the body.",
    "775": "Mice missing a DNA-copying enzyme are more easily damaged by radiation.",
    "793": "Mitochondria have nothing to do with cells killing themselves.",
    "811": "Mice missing the vitamin C transporter have way more vitamin C in their brain and adrenal glands.",
    "820": "Cutting off the front end of RNA makes it easier to find where genes start.",
    "847": "New TB drugs often can't get deep into the dead tissue inside TB infections.",
    "960": "Eating a mix of heart-healthy foods every day lowers your chance of dying from heart disease.",
    "1104": "Stroke patients who were on the newer blood thinners are less likely to die in the hospital than those who were on warfarin.",
    "1132": "Immune T cells need small clusters of their receptors to switch on.",
    "1185": "The US could save up to 750 million dollars if 7% of people waiting for a kidney joined a national kidney swap program.",
    "1187": "YAP1 and TEAD team up, move into the cell's control center and help turn genes on.",
    "1199": "The gout drug colchicine only helped the heart because patients were also taking strong cholesterol pills.",
    "1202": "The middle of the immune cell clumps you get with TB causes inflammation.",
    "1204": "Hair stem cells that are resting carry two specific chemical tags on their DNA packaging.",
    "1216": "The protein TMEM27 on the surface of insulin-making cells gets cut off in humans.",
    "1226": "Losing TET proteins can lead to serious problems like blood cancers.",
    "1271": "How badly amyloid disease has hurt the heart can be seen from how deep the damage shows up on a heart MRI scan.",
    "1273": "The motor protein Kip3 that slides along the cell's skeleton helps the cell set up properly when it divides.",
    "1282": "Using the drug Dapsone for a nasty skin ulcer disease is only based on stories from doctors, not real studies.",
    "1320": "Human brain support cells put into animals can't connect with the animal's own neurons.",
    "1359": "The quit-smoking pill varenicline alone works better after 12 weeks than combining it with nicotine patches or other pills.",
    "1368": "Not getting enough vitamin D changes when your baby is born.",
    "1370": "Not getting enough vitamin D has nothing to do with how much your baby weighs at birth.",
}


def main() -> None:
    svc = _service("test", "BAAI/bge-base-en-v1.5")
    svc.warm_dense_index()
    orig = {q.query_id: q.text for q in svc.dataset.queries}
    qrels = svc.dataset.qrels
    assert len(CASUAL) == 50

    def run(texts):
        out = {"bm25": [], "dense": [], "hybrid": []}
        per = {}
        for qid, t in texts.items():
            lex = svc.bm25.search(t, top_k=50)
            sem = svc.dense.search(t, top_k=50)
            r = {
                "bm25": [h.document.doc_id for h in lex[:10]],
                "dense": [h.document.doc_id for h in sem[:10]],
                "hybrid": [
                    h.document.doc_id
                    for h in reciprocal_rank_fusion(
                        [lex, sem], top_k=TOP_K, k=1, weights=[1.0, 3.0]
                    )
                ],
            }
            rel = {d for d, s in qrels[qid].items() if s > 0}
            for m, ids in r.items():
                out[m].append(
                    (ndcg_at_k(ids, qrels[qid], 10), ids[0] in rel, any(d in rel for d in ids))
                )
            per[qid] = {m: round(ndcg_at_k(ids, qrels[qid], 10), 3) for m, ids in r.items()}
        return {
            m: {
                "nDCG@10": round(sum(x[0] for x in v) / len(v), 3),
                "top1": sum(x[1] for x in v),
                "top10": sum(x[2] for x in v),
            }
            for m, v in out.items()
        }, per

    o, po = run({q: orig[q] for q in CASUAL})
    c, pc = run(CASUAL)
    for m in o:
        print(f"{m:7s} original {o[m]}  casual {c[m]}")
    json.dump(
        {
            "original": o,
            "casual": c,
            "per_query": {
                q: {
                    "original_text": orig[q],
                    "casual_text": CASUAL[q],
                    "original": po[q],
                    "casual": pc[q],
                }
                for q in CASUAL
            },
        },
        open(PROJECT_ROOT / "results" / "casual_queries.json", "w", encoding="utf-8"),
        indent=1,
        ensure_ascii=False,
    )


if __name__ == "__main__":
    main()
