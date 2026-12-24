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

**Test.** `src/round1.py`, run after the prediction was committed. Tables in `results/round1/`.

| Situation | Clips | Clips with one bark | Clips with a rhythm |
|---|---|---|---|
| disturbance | 99 | 5 | 91 |
| isolation | 385 | 233 (61%) | 102 |
| play | 209 | 17 | 170 |

- By the rule, 10 of 10 dogs pass, so the gaps are kept inside clips.
- But the cutting is uneven. 61% of isolation clips hold a single bark (Roodie 92 of 105, Luke 68 of 86, Zoe 39 of 45).
- Raw archive (archive.org/details/dog-barks-raw): all 693 labelled clips are there with the same name and the same size in bytes. The raw version is cut in the same places, so the long silences between clips are gone there too.
- The authors' bark logs in the raw archive settle the labels. They write "Alert" for the doorbell visits (letter A) and "Contact" for barks they also call "isolation barks" (letter C). So aggression = disturbance and contact = isolation, no longer a guess.
- The archive also has filtered copies of the clips made for marking barks by hand. They can check the bark counter.

**Prediction check.** First part right: 10 of 10 dogs pass. Second part wrong: isolation is the worst situation, not disturbance.

**What failed.** My rule was too easy. It asked if some clips keep gaps, not if the cutting is fair. Clip length and bark count now give the situation away for a reason that comes from the editor, not the dog. A first version of the recording id also split Zoe's takes because of dates in the file names. It is fixed.

**Decision (safer option).** From round 2, use only gaps inside a clip. Never use clip length, number of clips or number of barks as a feature. Report them only as a warning baseline. Long isolation gaps are missing, so results speak for gaps inside a bout, not for all barking.

**Next question.** With only the gaps inside clips, can a model tell the situation of a dog it has never heard?

Ten dogs is a pilot, not proof.

## Round 2, 2026-12-24

**Question.** With only the gaps inside clips, can a model tell the situation of a dog it has never heard?

**Read.** Molnár et al. 2008, *Animal Cognition* 11(3), 389-400, https://doi.org/10.1007/s10071-007-0129-9

- 14 Mudi dogs, 6646 barks, six situations. They also held out whole dogs.
- 43% of barks were put in the right situation, against 18% for guessing. "Alone" (15%) and "play" (6%) were among the worst.
- They cut the audio into single barks, so the gaps were thrown away. The authors say this removes a cue people use. That is the hole this project looks into.

**Existing work.** No GitHub repo found that tests gaps on this data. The model is a plain linear discriminant, a few lines, so no package was needed.

**One change.** Add a model that sees only gaps.

- Bark times come from the authors' own hand-placed marks, found in the raw archive: 665 of 693 clips, 4579 barks. The paper reports 4672. The other 28 clips had no certain match and are left out.
- My automatic counter found 85% of the hand marks (within 0.1 s), and 82% of what it found was a real mark. So the hand marks are the safer choice.
- A gap is the silence from the end of one mark to the start of the next, inside one clip. Touching barks count as a 0.01 s gap.
- One row per recording (all clips of one take together), with at least 2 gaps.
- Two features: the typical gap (median of log gap) and how much gaps vary (spread of log gap).
- Linear discriminant, equal weight per situation, no settings to tune. Each dog is predicted by a model trained on the other nine.
- Chance is 1/3. The simple baseline always says the commonest situation. A warning baseline sees only how the clips were cut.
- 5000 shuffles of the labels inside each dog give the p value.

**Prediction (2026-12-24 13:04 PST, before running).** Gaps alone beat chance, but not by much: mean balanced accuracy between 0.45 and 0.55. Most of it comes from isolation. Play against disturbance stays near a coin flip, 0.60 or lower.

**Proved wrong if.** The mean is outside 0.45 to 0.55, or p is 0.05 or more, or play against disturbance goes above 0.60.

**Test.** `src/round2.py`. 165 recordings from 10 dogs. Tables in `results/round2/`.

| Test | Mean over dogs | 95% interval | Chance | p |
|---|---|---|---|---|
| Gaps alone | 0.514 | 0.366 to 0.662 | 0.333 | 0.0002 |
| Always the commonest situation | 0.367 | | 0.333 | |
| Cutting only (warning) | 0.608 | 0.521 to 0.696 | 0.333 | 0.0002 |
| Play or disturbance, gaps alone | 0.701 | 0.531 to 0.870 | 0.500 | 0.0002 |

Gaps alone, each held-out dog: Roodie 0.867, Mac 0.681, Siggy 0.583, Keri 0.572, Farley 0.556, Louie 0.533, Rudy 0.500, Zoe 0.389, Freid 0.375, Luke 0.083.

Hit rate by situation: play 0.738, disturbance 0.508, isolation 0.410. Typical gap: isolation 0.82 s, disturbance 0.51 s, play 0.43 s.

**Prediction check.** The mean and p were right. Two parts were wrong. Play against disturbance reached 0.701, above my limit of 0.60. And isolation was the hardest situation, not the easiest.

**What failed.**

- Luke scored 0.083, far below guessing. Luke and Zoe have only 2 isolation recordings each that can be used.
- The cutting-only baseline scored higher than gaps (0.608). It uses no gaps at all. So the way the clips were cut carries the situation, and some of the gap result may come from that too: an editor who cuts at long silences also decides which gaps survive.
- The interval over dogs is wide.

**Next question.** The two features ignore order. Does the order of the gaps, measured as surprisal, add anything on new dogs?

Ten dogs is a pilot, not proof.

Correction: the round 2 entry first said 171 recordings. The table adds up to 165. Fixed.

## Round 3, 2026-12-24

**Question.** Does the order of the gaps, measured as surprisal, add anything on dogs the model has never heard?

**Read.** Ravignani and Norton 2017, *Journal of Language Evolution* 2(1), 4-19, https://doi.org/10.1093/jole/lzx002

- Measures like the average and the spread ignore order. Two rhythms can share them and still be different.
- Shuffling the gaps keeps the average and spread and destroys the order. So a shuffle is the fair test for order.

**Built on.** The variable-order model in groove-surprisal (`ngram.py`). That repo is not changed. Here the symbols are gap sizes instead of drum hits, and there is no bar position.

**One change.** Add surprisal. Everything else stays as in round 2: same marks, same 165 recordings, same hold-out.

- Gaps are sorted into 4 sizes, with limits set on the training dogs. The model looks back 2 gaps at most. Both were fixed in advance. No other values were tried.
- Version A (the main test): the two round 2 features, plus mean surprisal, plus how many bits the context saves.
- Version B: one surprisal model per situation, pick the least surprised. B0 is the same but blind to order.
- All versions are reported, whatever they score.
- The null: shuffle the gaps inside each clip 1000 times and rerun everything.
- Checked first on made-up barks. It finds order when only the order differs, loses it after a shuffle, and stays at chance when there is none.

**Prediction (2026-12-24 13:06 PST, before running).** Order adds nothing we can see. A minus round 2 lands between -0.05 and +0.05, and the order shuffle gives p of 0.05 or more for A and for B. Reason: clips are short and long silences were cut, so there is little order left to learn.

**Proved wrong if.** A beats round 2 by more than 0.05, or drops by more than 0.05, or p for order is below 0.05 in A or B.

**Test.** `src/round3.py`. 165 recordings, 3908 gaps, 10 dogs. Tables in `results/round3/`.

| Version | Mean over dogs | 95% interval | Same with order shuffled | p for order |
|---|---|---|---|---|
| Round 2, gaps alone | 0.514 | 0.366 to 0.662 | | |
| A, gaps plus surprisal (main test) | 0.474 | 0.388 to 0.560 | 0.436 | 0.005 |
| B, least surprised situation | 0.613 | 0.482 to 0.743 | 0.577 | 0.051 |
| B0, as B but blind to order | 0.575 | 0.422 to 0.728 | 0.575 | |
| A minus round 2 | -0.040 | -0.117 to 0.037 | | |
| B minus B0 | 0.038 | -0.032 to 0.107 | | |

Version A, each held-out dog: Roodie 0.644, Mac 0.614, Farley 0.556, Louie 0.533, Rudy 0.500, Siggy 0.458, Keri 0.422, Zoe 0.389, Freid 0.375, Luke 0.250. Chance is 0.333.

**Prediction check.** Half right. Surprisal did not beat the plain gaps (-0.040, inside my limits). But I said the shuffle would show no order effect, and for A it did (p = 0.005). B just missed (p = 0.051).

**What failed.**

- Surprisal made the main model no better, and maybe slightly worse. Two more numbers with only 165 recordings add noise.
- There is a trace of order: real order beats shuffled order in A. It is small, and it does not help overall.
- B has the highest score, but A was named as the main test in advance, so B is not promoted. It stays as an idea to test on new data.
- The cutting problem from round 2 is still open. All results so far come from one team's cuts.

**Next question.** Does any of this hold on other dogs, recorded and cut by other people?

Ten dogs is a pilot, not proof.

## Round 4, 2026-12-24

**Question.** Does any of this hold on other dogs, recorded and cut by other people? And does round 2 survive when every clip is cut by the same rule?

**Read.** Lekhak, Wang, Dang and Zhu 2025, *Proceedings of the 33rd ACM International Conference on Multimedia*, 13369-13375, https://doi.org/10.1145/3746027.3758298

- DogSpeak: 77,202 bark sequences from 156 dogs, taken from online videos.
- A sequence ends at a pause longer than 0.5 s. One rule for every clip, whatever the dog was doing.
- It has dog, sex and breed, but no situations.

**Looking for data with other dogs.**

| Data | Situations | Dog names | Gaps | Use |
|---|---|---|---|---|
| DogSpeak | no | yes, 156 | up to about 0.5 s | names only |
| Barkopedia activity and environment (MIT) | yes, 8 activities | no | up to about 0.5 s, some longer | main test |
| Dog play pant, zenodo.org/records/23806945 | play only | yes, 17 | whole sessions | not used, one situation cannot be scored |
| Mescalina and EmoDog (Mexico, Hungary) | yes | yes | yes | no open download found |

- The Barkopedia clips have no dog names, but 953 of 12,980 clips are the same files as in DogSpeak (same SHA-256), so those dogs are known.
- Only 13 named "alerting" clips hold 3 or more barks. That is too few to score each dog, so I cannot give a real balanced accuracy per dog here. The score is over clips.
- No model here has heard any of these dogs, because it is trained only on the first 10. So whole dogs are still held out.
- One dog can give many clips and most dogs are unknown, so the interval and p for this part are too optimistic.

**Matching situations.** "Alerting to sounds" = disturbance. "Playing with human", "with other animals" and "with toy" = play. There is no isolation, so this is a two-way test and chance is 0.50. The activity labels came from a vision model and were then checked by people.

**Part 1, fair cut (one change from round 2).** Cut every clip of the first 10 dogs again at the same silence limit, and use only gaps up to that limit. Main limit 0.5 s, the DogSpeak rule. Limits of 1.0 s and 2.0 s are also reported. Same marks, features, model and hold-out as round 2.

**Part 2, other dogs (one change: the dogs).** Train on play and disturbance clips of the first 10 dogs. Test on the other dogs. The same automatic bark counter is used on both, because there are no hand marks for the new dogs. Same 0.5 s limit on both. The "least surprised" idea from round 3 (version B) is run too, as a second test.

**Prediction (2026-12-24 13:14 PST, before running).** Part 1: the score falls to 0.45 or lower at 0.5 s, because part of round 2 came from the editor's cuts. Part 2: near a coin flip, between 0.45 and 0.55, for the main test.

**Proved wrong if.** Part 1 stays above 0.45. Part 2 lands outside 0.45 to 0.55.

**Test.** `src/other_dogs.py` and `src/round4.py`. Tables in `results/round4/`.

Part 1, fair cut, first 10 dogs, three situations, chance 0.333:

| Silence limit | Recordings | Mean over dogs | 95% interval | p |
|---|---|---|---|---|
| 0.5 s (main) | 144 | 0.484 | 0.321 to 0.647 | 0.0008 |
| 1.0 s | 149 | 0.548 | 0.368 to 0.729 | 0.0002 |
| 2.0 s | 154 | 0.573 | 0.397 to 0.749 | 0.0002 |

At 0.5 s, each held-out dog: Rudy 0.833, Mac 0.790, Roodie 0.722, Siggy 0.508, Zoe 0.500, Farley 0.352, Freid 0.348, Keri 0.333, Luke 0.250, Louie 0.200.

Part 2, play or disturbance, chance 0.50:

| Test | Clips | Score | 95% interval | p |
|---|---|---|---|---|
| First 10 dogs, held out, same settings | 190 | 0.705 | 0.572 to 0.837 | |
| Other dogs, gaps alone (main) | 1964 | 0.467 | 0.442 to 0.493 | 0.996 |
| Other dogs, least surprised | 1964 | 0.467 | 0.443 to 0.491 | 0.996 |

The first row is a mean over dogs with an interval over dogs. The other two are over clips, so their intervals are too narrow.

Typical gap inside a clip (automatic counter, 0.5 s limit): first 10 dogs, disturbance 0.15 s and play 0.33 s. Other dogs, disturbance 0.19 s and play 0.17 s.

**Prediction check.** Part 1 wrong: the score stayed above 0.45 (0.484). Part 2 right: 0.467 is inside 0.45 to 0.55.

**What failed.**

- The pattern did not move to other dogs. On the first 10 dogs, play gaps are about twice as long as disturbance gaps. On the other dogs they are about the same.
- The score on other dogs is a little below a coin flip. The model said disturbance too often: hit rate 0.65 for disturbance and 0.29 for play.
- A real balanced accuracy for each of the other dogs was not possible: only 6 named dogs had both situations, 5 of them with a single disturbance clip.
- Things that differ between the two datasets, and that this test cannot pull apart: the dogs and breeds, what counts as "alerting" (a doorbell visit against any sound in an online video), the audio cleaning, and labels first made by a vision model.
- In Part 1 the interval over dogs reaches down past chance, and 3 of 10 dogs do most of the work.

**Next question.** Is it the dogs or the labels? It needs dogs filmed in the same situations as the first study (doorbell, alone, play), uncut, with dog names. The Mescalina and EmoDog teams have such recordings and would have to be asked.

Ten dogs is a pilot, not proof.

## Every version tried

| Round | Version | Score | Chance | Named as main test in advance |
|---|---|---|---|---|
| 2 | Gaps alone | 0.514 | 0.333 | yes |
| 2 | Cutting only (warning) | 0.608 | 0.333 | no |
| 2 | Play or disturbance | 0.701 | 0.500 | no |
| 3 | A, gaps plus surprisal | 0.474 | 0.333 | yes |
| 3 | B, least surprised | 0.613 | 0.333 | no |
| 3 | B0, least surprised, blind to order | 0.575 | 0.333 | no |
| 4 | Fair cut 0.5 s | 0.484 | 0.333 | yes |
| 4 | Fair cut 1.0 s | 0.548 | 0.333 | no |
| 4 | Fair cut 2.0 s | 0.573 | 0.333 | no |
| 4 | Other dogs, gaps alone | 0.467 | 0.500 | yes |
| 4 | Other dogs, least surprised | 0.467 | 0.500 | no |

The loop stops here: round 4 is done.
