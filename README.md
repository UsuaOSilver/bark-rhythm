# bark-rhythm

Can bark rhythm alone (the gaps between barks) tell a dog's situation, for dogs the model has never heard?

A pilot with 10 dogs. Ten dogs can suggest an answer, not prove one.

## Result

Gaps alone beat chance on held-out dogs from the same study (0.51, chance 0.33, 10 dogs).

Two things weaken that result.

- How the clips were cut predicted the situation even better (0.61), with no gaps used. So part of the 0.51 may come from the editing. With one cut rule for every clip, the score is 0.48, and its interval (0.32 to 0.65) includes chance.
- The pattern did not carry over to other dogs from online videos (0.47, chance 0.50).

See [LOG.md](LOG.md) for every round, every version and the limits.

![Scores on dogs the model had not heard](results/figure.png)

## How it works

One small round at a time: read, guess, change one thing, test, log. Every round is in [LOG.md](LOG.md), with the guess written before the test.

## Data

No audio is stored here.

- Labelled clips: [cgeorgiaw/animal-sounds](https://huggingface.co/datasets/cgeorgiaw/animal-sounds), folder `dogs/`, 693 clips, CC BY 4.0
- Raw archive, with the authors' logs and hand-placed bark marks: [dog-barks-raw](https://archive.org/details/dog-barks-raw). No licence stated, so nothing from it is copied here
- Other dogs: [Barkopedia activity and environment](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env), MIT. Dog names, where known, from [DogSpeak](https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset), CC BY-NC-SA 4.0
- Source study: Yin S, McCowan B (2004). Barking in domestic dogs: context specificity and individual identification. *Animal Behaviour* 68(2), 343-355. https://doi.org/10.1016/j.anbehav.2003.07.016

## Rules

- Whole dogs are held out, by the `name` column
- Pieces of one recording (1a, 1b, 1c) stay together
- Balanced accuracy, for each dog, against chance and a simple baseline
- Recordings only, no sound played to animals

## Run

```
pip install numpy pandas scipy matplotlib soundfile pytest
python -m pytest tests
python src/round1.py path/to/dogs results/round1
python src/marks.py results/round1/clips.csv path/to/marked_wavs marks.csv
python src/round2.py marks.csv results/round1/clips.csv results/round2
python src/round3.py marks.csv results/round3
python src/other_dogs.py path/to/barkopedia other_marks.csv
python src/auto_marks.py results/round1/clips.csv path/to/dogs auto_marks.csv
python src/round4.py marks.csv auto_marks.csv other_marks.csv results/round4
python src/figure.py results
```
