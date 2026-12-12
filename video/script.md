# Video narration script: Machine Unlearning by Matching Held-Out Behavior

CS 289A final-project video. **Hard limit: 3:00.** At ~150 words per minute this script
runs **about 2:38** (349 words). The course requires every voice in the video to be one of
yours, so record it yourselves. The video contains no synthetic speech.

* The text below is the same as `content.js` (the source the slides and the renderer use).
  If you change wording, edit `content.js` as well. Animation cues are tied to phrases there.
* Suggested split (optional): **Speaker A** slides 1–3, **Speaker B** slides 4–6,
  **Speaker C** slides 7–10. Mixing voices is fine because each slide is its own clip.
* Pace: calm, about 2.5 words per second. If the recorder's estimate goes above 2:55,
  re-record the longest slides a little faster rather than cutting content.

| # | Slide | Starts (default) | Length |
|---|-------|------------------|--------|
| 1 | Title | 0:00 | 6 s |
| 2 | Making a trained model forget | 0:06 | 15 s |
| 3 | What does Retrain do with the deleted images? | 0:21 | 19 s |
| 4 | Percentile-matched confidence targets | 0:40 | 21 s |
| 5 | Correcting Original's over-confidence | 1:01 | 16 s |
| 6 | Fit the targets with a short fine-tune | 1:17 | 19 s |
| 7 | Goal: behave like Retrain | 1:36 | 14 s |
| 8 | How close do we get to Retrain? | 1:50 | 21 s |
| 9 | What a small gap does not capture | 2:11 | 16 s |
| 10 | Takeaways | 2:28 | 10 s |

---

**1 · Title** *(grid of training images; 10% turn red, then fade out)*
> Hi, we're Bohan, Bingda, and Yangzhen, presenting machine unlearning by matching held-out behavior.

**2 · Motivation** *(forget set highlighted; Original → Retrain (182 epochs) vs. cheap update → f_u ≈ Retrain)*
> Sometimes a model must forget training data, say when a user withdraws consent. The gold standard, Retrain, retrains from scratch without that data, but it's expensive. Unlearning seeks a cheap update that behaves like Retrain.

**3 · Key observation** *(accuracy bars 100 / 94.7 / 94.4; confidence distributions; "unseen" banner)*
> How does Retrain treat deleted images? On CIFAR-10, the original model gets them all right. Retrain still gets 95% right, like test images, just less confidently: to Retrain, they're simply unseen. So instead of forcing wrong labels, we match the confidence of unseen data.

**4 · Method 1/3: percentile matching** *(log-odds formula; deleted vs. held-out dots, matched by rank)*
> We measure confidence by the true-class log-odds. Within each class, we rank deleted images by the original model's score, and give each the score of a held-out image at the same percentile. So a deleted cat at the 20th percentile gets the confidence of the 20th-percentile held-out cat.

**5 · Method 2/3: calibration** *(45,000 vs. 40,500 images; Retrain − Original curve, −0.5 on hard images; offset b and curve Δ)*
> One catch: the original model saw 10% more data, so on hard unseen images it's more confident than Retrain, by about half a log-odd. So we lower the targets, by a constant offset or a measured correction curve.

**6 · Method 3/3: fine-tuning** *(10 vs. 182 epochs; loss = CE + squared log-odds error; forget batch every 9th step; LR decay)*
> We then fine-tune for ten epochs instead of 182: cross-entropy on retained images, plus a squared loss pulling deleted images to their targets. Forget batches come every ninth step, so retain steps can't undo the forgetting, and the learning rate decays to zero.

**7 · Evaluation** *(UA / RA / TA / MIA cards with Retrain's values; AvgGap formula; tune → freeze → 12 test runs)*
> We use four standard metrics: forget error, retain and test accuracy, and a membership-inference rate. The goal is to match Retrain, so we report the average gap over twelve frozen test runs.

**8 · Results** *(AvgGap bars; noise floor 0.18; 12/12 per-run slope chart; fresh splits 0.40 vs 0.38)*
> Our best variant lands 0.34 points from Retrain, versus 1.23 for the strong baseline SalUn, winning all twelve runs. Two independent Retrains differ by 0.18. On fresh splits, a constant offset does just as well, so new requests need no new retrain.

**9 · Limitations** *(Venn diagram 169 / 76 / 161; limitation cards)*
> But a small gap isn't everything: our model and Retrain make similar numbers of mistakes, 245 versus 237, yet share only 76. Aggregate metrics hide this, and a stronger attack might tell them apart.

**10 · Takeaways** *(three takeaways; 0.34 / 1.23 / 0.18 / 10 vs 182; thanks + repo link)*
> In short: treat deleted data as unseen, calibrate the targets, and keep forgetting active to the end. Thanks for watching!

---

### Pronunciation

* **CIFAR-10**: "SEE-far ten" · **SalUn**: "SAL-un" · **log-odds**: "log odds" · **ViT** is not spoken.
* **0.34** → "zero point three four" · **1.23** → "one point two three" · **0.18** → "zero point one eight"
* **182** → "one eighty-two" · **245 versus 237** → "two forty-five versus two thirty-seven" · **76** → "seventy-six"

### Where the numbers come from (main.tex)

| Claim | Source |
|-------|--------|
| Original 100% / Retrain ≈95% on deleted images (UA 5.27) | Table 3 (Retrain row), Introduction |
| Retrain ≈ 0.5 log-odds less confident on the hardest 5–20% | Sec. 4.3, Fig. 1 (`data/development_quantile_correction.csv`) |
| 10 epochs vs 182 | Abstract, Appendix D |
| AvgGap 0.34 (Curve+Decay), 1.23 (SalUn), 12/12 wins, noise floor 0.18 | Table 3, Fig. 2 (`data/confirmation.csv`) |
| Fresh splits: Offset+Decay 0.40 vs Curve+Decay 0.38 (SalUn 1.17) | Table 3, Sec. 6.3 |
| 245 vs 237 errors, 76 shared, ≈13 by chance | Sec. 6.5, Table 7 |
| Confidence distributions on slide 3 | `data/pilot_agreement.json` (ResNet-18, deletion split 43) |
| Dots on slide 4 | Schematic, labelled as such on the slide |
