# Log

## Round 1, 2026-12-24

**Question.** Do the clips keep the real gaps between barks, or are they cut into single barks?

**Read.** Yin and McCowan 2004, *Animal Behaviour* 68(2), 343-355, https://doi.org/10.1016/j.anbehav.2003.07.016

- 10 dogs, 4672 barks, three situations: disturbance (doorbell), isolation, play.
- Mean gap between barks: isolation 3.5, disturbance 1.1, play 1.1 (F(2,17) = 13.11, P = 0.0004). The paper prints no unit.
- So gaps may pick out isolation, but the mean gap does not separate play from disturbance.
- Some disturbance barks run together, so their gaps could not be measured.
- The gap is not in the paper's list of model variables, and the paper does not report a test on held-out dogs.

**Existing work.** Searched GitHub for bark and rhythm repos. Found bark detectors, none that test gaps on this data. `thebeat` (van der Werff, Ravignani and Jadoul 2024, https://doi.org/10.3758/s13428-023-02334-8) handles rhythm sequences and may help from round 2.

**Labels.** Checked in metadata.csv, before opening any audio.

- 693 clips, 10 dogs: contact 385, play 209, aggression 99. Labels agree with the letter in every file name.
- Freid and Rudy have no contact clips. In the paper, Freidrich and Rudy are the two dogs with no isolation barks. So contact = isolation.
- Play = play. That leaves aggression = disturbance. This one is by elimination, not stated by the dataset.

**Rule, set before opening any audio.** A clip has a rhythm if it holds 3 or more barks (2 gaps). A dog passes if it has 3 or more such clips in at least 2 situations. The gaps are kept if 8 or more of the 10 dogs pass. Otherwise check the raw version.

**Change of plan.** From here the rounds run one after another. Each prediction is committed before its test and not edited afterwards.

**Prediction (2026-12-24 12:57 PST, before opening any audio).** The gaps are kept. The paper counts 4672 barks and there are 693 clips, about 6.7 barks per clip, so most clips should hold several barks. At least 8 of 10 dogs pass. Disturbance will be the worst situation: few clips, and barks that run together.

**Proved wrong if.** Fewer than 8 dogs pass the rule. The second part is wrong if disturbance does not have the lowest share of clips with a rhythm.
