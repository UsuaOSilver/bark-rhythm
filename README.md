# bark-rhythm

Can bark rhythm alone (the gaps between barks) tell a dog's situation, for dogs the model has never heard?

A pilot with 10 dogs. Ten dogs can suggest an answer, not prove one.

## How it works

One small round at a time: read, learn, guess, change one thing, test, log. Every round is in [LOG.md](LOG.md), with the guess written before the test.

## Data

No audio is stored here.

- Labelled clips: [cgeorgiaw/animal-sounds](https://huggingface.co/datasets/cgeorgiaw/animal-sounds), folder `dogs/`, 693 clips, CC BY 4.0
- Source study: Yin S, McCowan B (2004). Barking in domestic dogs: context specificity and individual identification. *Animal Behaviour* 68(2), 343-355. https://doi.org/10.1016/j.anbehav.2003.07.016

## Rules

- Whole dogs are held out, by the `name` column
- Pieces of one recording (1a, 1b, 1c) stay together
- Balanced accuracy, for each dog, against chance and a simple baseline
- Recordings only, no sound played to animals

## Run

```
pip install numpy pandas soundfile pytest
python -m pytest tests
python src/round1.py path/to/dogs results/round1
```
